"""Engineering-only event runner (STEP12K). Not a confirmatory simulator.

At nodes only: replan before starting another road edge; no replanning during
motion, boarding, alighting or charging. Constant-speed and optional
stop-to-stop edge motion share routing/insertion timing. No empirical residual,
return-home idle policy is silently approximated as supported.
Opt-in oracle information is exact only for deterministic pre-clipping demand.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from fleets.config import RunConfig
from fleets.state import FleetState, derive_stream_seed
from fleets.vehicle import Vehicle, stop_plan_masses
from fleets.network import RoadNetwork, RoadSegment
from fleets.motion import StopToStopNetwork
from fleets.dispatch.insertion import RideRequest, physics_edge_predictor
from fleets.dispatch.dispatcher import propose_round, apply_round
from fleets.dispatch.placebo import PlaceboPolicy
from fleets.dispatch.objectives import InsertionDelta, score_insertion
from fleets.energy.plant import EnergyPlant
from fleets.energy.predictor import build_predictor
from fleets.energy.information import InformationPolicy, build_information_predictor
from fleets.charging import (ReserveScreen, ChargingPolicy,
                             begin_charge, finish_charge)
from fleets.metrics import RunMetrics


class SimulationError(RuntimeError):
    """Invalid/incomplete physical run; must not be treated as a valid result."""


@dataclass(frozen=True)
class _Action:
    kind: str
    start: float
    end: float
    payload: object


@dataclass(frozen=True)
class SimulationResult:
    summary: dict
    # Trace is optional and intended for engineering verification only.
    events: tuple[dict, ...]
    # Node remains last completed node for horizon-truncated motion.
    terminal_positions: tuple[dict, ...]


def run_simulation(config: RunConfig, fleet: FleetState, network: RoadNetwork,
                   requests, *, horizon_s: float, stations, charging_policy: ChargingPolicy,
                   trace: bool = False, information_policy: InformationPolicy | None = None,
                   placebo_policy: PlaceboPolicy | None = None) -> SimulationResult:
    """Consume a fresh fleet state; one independent, finite event-driven run.

    All actual energy is from the plant (motion) or explicit auxiliary/charge
    accounting. The ranking predictor never sets SOC. Requests are exposed
    on [0,horizon); actions ending at horizon are completed, but no new action
    starts there. Only successful runs return metrics. On exception discard
    the mutated fleet and reconstruct it from initial inputs.
    """
    if not isinstance(config, RunConfig) or not isinstance(fleet, FleetState) or not isinstance(network, RoadNetwork):
        raise TypeError('expected RunConfig, FleetState, RoadNetwork')
    if isinstance(horizon_s, bool) or not isinstance(horizon_s, (int,float)) or not math.isfinite(horizon_s) or horizon_s <= 0:
        raise ValueError('horizon must be finite and positive')
    horizon = float(horizon_s)
    dynamic = isinstance(network, StopToStopNetwork)
    if dynamic and network.motion_parameters[:2] != (config.vehicle.accel_max, config.vehicle.brake_max):
        raise ValueError('motion acceleration/braking must match vehicle parameters')
    if config.clock != 'event' or config.service.idle_policy != 'stay':
        raise ValueError('engineering runner supports event clock and stay idle only')
    if config.energy.plant_model not in ('physics', EnergyPlant.model_id) or config.energy.error_model != 'none' or config.energy.error_scale != 0:
        raise ValueError('engineering runner supports deterministic physical plant only')
    if config.dispatch.algorithm not in ('greedy', 'hungarian'):
        raise ValueError('unsupported algorithm')
    score_insertion(InsertionDelta(0,0,0), config.dispatch)
    if placebo_policy is not None:
        if not isinstance(placebo_policy, PlaceboPolicy):
            raise TypeError('expected PlaceboPolicy')
        placebo_policy.validate_baseline(config.dispatch)
    if fleet.seed != config.seed:
        raise ValueError('fleet/config seeds differ')
    vehicles = tuple(fleet.vehicles.values())
    if not vehicles:
        raise ValueError('empty fleet')
    for v in vehicles:
        if (v.params != config.vehicle or v.node not in network.graph or v.home_node not in network.graph
                or v.status != 'idle' or v.planned_stops or v.onboard_request_ids):
            raise ValueError('requires fresh homogeneous fleet at valid nodes')
    rs = tuple(requests)
    if any(not isinstance(r,RideRequest) for r in rs) or len({r.request_id for r in rs}) != len(rs):
        raise ValueError('invalid or duplicate requests')
    if any(r.pickup_node not in network.graph or r.dropoff_node not in network.graph for r in rs):
        raise ValueError('request node missing from network')
    arrivals = sorted((r for r in rs if r.arrival_s < horizon), key=lambda r:r.arrival_s)
    screen = ReserveScreen(network, stations, charging_policy)
    if charging_policy.trigger_fraction < config.vehicle.reserve_fraction:
        raise ValueError('charging trigger below reserve')
    if information_policy is None:
        predictor = physics_edge_predictor(build_predictor(config.energy.predictor_model,
            reference_speed_mps=config.energy.predictor_reference_speed_mps))
    else:
        predictor = build_information_predictor(config, network, information_policy)
    plant = EnergyPlant()
    metrics = RunMetrics(vehicles, seed=config.seed, config_fingerprint=config.fingerprint())
    service = config.service
    pending, registry, onboard = {}, {}, {}
    active, charge_destination = {}, {}
    idle_since = {v.vehicle_id:0. for v in vehicles}
    events, positions = [], []
    completed_charges = partial_charges = prediction_id = 0
    round_index = arrival_index = window_index = 0
    placebo_counts = dict(rounds=0, eligible_rounds=0, energy_changed_rounds=0,
                          placebo_changed_rounds=0, changed_requests=0)
    # Urgency is an extra dispatch epoch, not an objective or priority boost.
    urgent = sorted({max(r.arrival_s, r.arrival_s + service.max_wait_s - config.dispatch.urgent_slack_s) for r in arrivals})
    urgent_index = 0

    def emit(kind, now, **payload):
        if trace:
            events.append(dict(kind=kind, time_s=now, **payload))

    def stationary(v, start, end, *, powered=True):
        if end <= start:
            return
        wh = v.params.aux_power_w*(end-start)/3600 if powered else 0.
        before = v.soc_wh
        if wh > before + 1e-9:
            raise SimulationError(f'auxiliary energy deficit for {v.vehicle_id!r} at {end}')
        after = max(0., before-wh)
        metrics.record_stationary(v.vehicle_id, start_s=start, duration_s=end-start,
                                  auxiliary_wh=wh, soc_before_wh=before, soc_after_wh=after)
        v.soc_wh = after

    def start_action(v, kind, now, duration, payload):
        if duration <= 0 or not math.isfinite(now+duration) or now+duration <= now:
            raise SimulationError('nonpositive or unrepresentable action duration')
        active[v.vehicle_id] = _Action(kind, now, now+duration, payload)
        v.status = kind

    def complete(v, action, end):
        nonlocal completed_charges, partial_charges, prediction_id
        vid = v.vehicle_id
        full = end == action.end
        if action.kind == 'moving':
            seg = action.payload
            elapsed = end-action.start
            if elapsed > 0:
                if dynamic:
                    profile = network.profile_for(seg)
                    slices = profile.slices(None if full else elapsed,
                                            max_step_s=network.motion_parameters[2])
                    distance, net_energy, offset = 0., [], 0.
                    p = predictor(v, seg, v.passenger_count) if full else None
                    for part in slices:
                        result = plant.calculate_segment(v, distance_m=part.distance_m,
                            duration_s=part.duration_s, speed_start_mps=part.speed_start_mps,
                            speed_end_mps=part.speed_end_mps, grade=seg.grade)
                        if result.energy_deficit_wh > 1e-9:
                            raise SimulationError(f'motion energy deficit for {vid!r} at {action.start+offset+part.duration_s}')
                        metrics.record_motion(vid,result,start_s=action.start+offset)
                        v.soc_wh = result.soc_after_wh
                        distance += part.distance_m
                        offset += part.duration_s
                        net_energy.append(result.net_battery_energy_wh)
                    if not math.isclose(offset, elapsed, rel_tol=1e-9, abs_tol=1e-8):
                        raise SimulationError('motion duration mismatch')
                    if full and not math.isclose(distance, seg.distance_m, rel_tol=1e-9, abs_tol=1e-8):
                        raise SimulationError('motion distance mismatch')
                    reference = math.fsum(net_energy)
                    frac = min(1.,distance/seg.distance_m)
                else:
                    frac = min(1.,elapsed/seg.travel_time_s)
                    distance = seg.distance_m if full else seg.distance_m*frac
                    speed = seg.distance_m/seg.travel_time_s
                    p = predictor(v, seg, v.passenger_count) if full else None
                    result = plant.calculate_segment(v, distance_m=distance, duration_s=elapsed,
                                    speed_start_mps=speed, speed_end_mps=speed, grade=seg.grade)
                    if result.energy_deficit_wh > 1e-9:
                        raise SimulationError(f'motion energy deficit for {vid!r} at {end}')
                    metrics.record_motion(vid, result, start_s=action.start)
                    v.soc_wh = result.soc_after_wh
                    reference = result.net_battery_energy_wh
                if full:
                    # Match a full executed edge estimate to its total plant demand.
                    metrics.record_prediction(prediction_id, predicted_wh=p, reference_wh=reference)
                    prediction_id += 1
                    v.node = seg.target
                    emit('edge_complete',end,vehicle_id=vid,node=v.node,distance_m=distance)
                else:
                    positions.append(dict(vehicle_id=vid,source=seg.source,target=seg.target,
                                          edge_key=seg.edge_key,fraction=frac))
        elif action.kind in ('boarding','alighting'):
            stationary(v,action.start,end)
            if full and action.kind == 'boarding':
                stop = action.payload
                if v.planned_stops[0] != stop:
                    raise SimulationError('boarding plan changed')
                metrics.pickup(vid,stop.request_id,time_s=end)
                v.board_passenger(stop.request_id)
                v.planned_stops.pop(0)
                onboard[stop.request_id] = end
                emit('pickup',end,vehicle_id=vid,request_id=stop.request_id)
        elif action.kind == 'charging':
            session = action.payload
            if full:
                finish_charge(v,session,now_s=end)
                metrics.record_charge(session)
                completed_charges += 1
                emit('charge_complete',end,vehicle_id=vid)
            elif end > action.start:
                grid = (end-action.start)*session.station.grid_power_w/3600
                added = grid*session.station.efficiency
                partial = replace(session,end_s=end,target_soc_wh=session.initial_soc_wh+added,
                                  battery_added_wh=added,grid_energy_wh=grid,loss_wh=grid-added)
                # Final accounting only; no dispatch after a partial charge.
                finish_charge(v,partial,now_s=end)
                metrics.record_charge(partial)
                partial_charges += 1
                v.status = 'charging'
                emit('charge_censored',end,vehicle_id=vid)
        else:
            raise SimulationError('unknown active action')
        if full:
            del active[vid]
            v.status = 'idle'
            idle_since[vid] = end
            stop_plan_masses(v,v.planned_stops)

    def arrive_stop(v, now):
        """Start mandatory stop service at a node; handle zero dwell inline."""
        stop = v.planned_stops[0]
        vid = v.vehicle_id
        if stop.kind == 'pickup':
            if service.board_dwell_s:
                start_action(v,'boarding',now,service.board_dwell_s,stop)
            else:
                metrics.pickup(vid,stop.request_id,time_s=now)
                v.board_passenger(stop.request_id); v.planned_stops.pop(0)
                onboard[stop.request_id] = now
                emit('pickup',now,vehicle_id=vid,request_id=stop.request_id)
        else:
            metrics.dropoff(vid,stop.request_id,time_s=now)
            v.dropoff_passenger(stop.request_id); v.planned_stops.pop(0)
            del onboard[stop.request_id]
            emit('dropoff',now,vehicle_id=vid,request_id=stop.request_id)
            if service.alight_dwell_s:
                start_action(v,'alighting',now,service.alight_dwell_s,stop)
        stop_plan_masses(v,v.planned_stops)

    def settle(v, now):
        """Handle compulsory local stops or charging before dispatch."""
        vid = v.vehicle_id
        while vid not in active and v.planned_stops and v.planned_stops[0].node == v.node:
            arrive_stop(v,now)
        if vid in active or v.planned_stops or v.status == 'stranded':
            return
        if vid not in charge_destination and v.soc_wh <= v.params.battery_wh*charging_policy.trigger_fraction + 1e-8:
            route = screen.reachable_station(v,node=v.node,soc_wh=v.soc_wh)
            if route is None:
                v.status = 'stranded'
                emit('stranded',now,vehicle_id=vid)
                return
            charge_destination[vid] = route.station
        station = charge_destination.get(vid)
        if station is not None and station.node == v.node:
            del charge_destination[vid]
            if v.soc_wh >= v.params.battery_wh*charging_policy.target_fraction:
                return
            session = begin_charge(v,station,now_s=now,policy=charging_policy)
            active[vid] = _Action('charging',now,session.end_s,session)
            emit('charge_start',now,vehicle_id=vid)

    def schedule(v,now):
        vid = v.vehicle_id
        settle(v,now)
        if vid in active or v.status == 'stranded':
            return
        station = charge_destination.get(vid)
        target = station.node if station else (v.planned_stops[0].node if v.planned_stops else None)
        if target is not None:
            segs = network.route_segments(v.node,target)
            if not segs:
                raise SimulationError('unsettled local action')
            seg = segs[0]
            start_action(v,'moving',now,seg.travel_time_s,seg)

    now = 0.
    while True:
        # Idle intervals end at every epoch. Busy action energy is booked at
        # its completion, or at the terminal cut; no busy vehicle is eligible.
        for v in vehicles:
            vid = v.vehicle_id
            action = active.get(vid)
            if action is None:
                stationary(v,idle_since[vid],now,powered=v.status!='stranded')
                idle_since[vid] = now
            elif action.end <= now or now == horizon:
                complete(v,action,now)
        if now == horizon:
            # A previously committed dropoff occurs at arrival (before dwell).
            # Do not lose that event when arrival equals the horizon. Zero-dwell
            # local pickups are also instantaneous; never start positive dwell.
            for v in vehicles:
                vid = v.vehicle_id
                while vid not in active and v.planned_stops and v.planned_stops[0].node == v.node:
                    stop = v.planned_stops[0]
                    if stop.kind == 'pickup' and service.board_dwell_s > 0:
                        break
                    if stop.kind == 'pickup':
                        metrics.pickup(vid,stop.request_id,time_s=now)
                        v.board_passenger(stop.request_id)
                        onboard[stop.request_id] = now
                        emit('pickup',now,vehicle_id=vid,request_id=stop.request_id)
                    else:
                        metrics.dropoff(vid,stop.request_id,time_s=now)
                        v.dropoff_passenger(stop.request_id)
                        del onboard[stop.request_id]
                        emit('dropoff',now,vehicle_id=vid,request_id=stop.request_id)
                    v.planned_stops.pop(0)
                    if stop.kind == 'dropoff' and service.alight_dwell_s > 0:
                        break
                stop_plan_masses(v,v.planned_stops)
            # Pending requests whose deadline is exactly the horizon are rejected;
            # those with later deadlines are censored, not classified as rejection.
            for rid,r in pending.items():
                if r.arrival_s + service.max_wait_s <= now:
                    metrics.reject(rid,time_s=now)
                    emit('reject',now,request_id=rid)
            break
        while arrival_index < len(arrivals) and arrivals[arrival_index].arrival_s <= now:
            r = arrivals[arrival_index]; arrival_index += 1
            registry[r.request_id] = pending[r.request_id] = r
            metrics.register_request(r)
            emit('request',now,request_id=r.request_id)
        # Committed passengers' service precedes re-optimization.
        for v in vehicles:
            settle(v,now)
        # At exact deadline allow zero-wait boarding; reject after proposal.
        if pending:
            for _ in range(config.dispatch.max_rounds):
                available = [v.vehicle_id for v in vehicles if v.vehicle_id not in active
                             and v.vehicle_id not in charge_destination and v.status!='stranded']
                if not available:
                    break
                proposal = propose_round(vehicles,tuple(pending.values()),available_vehicle_ids=available,
                    requests=registry,onboard_pickup_s=onboard,network=network,service=service,
                    dispatch=config.dispatch,now_s=now,edge_predictor=predictor,
                    tie_seed=derive_stream_seed(config.seed,f'dispatch_round_{round_index}'),common_filter=screen,
                    placebo_policy=placebo_policy, placebo_seed=(derive_stream_seed(config.seed,f'placebo_round_{round_index}')
                        if placebo_policy is not None else None))
                if proposal.placebo is not None:
                    d = proposal.placebo
                    placebo_counts['rounds'] += 1
                    placebo_counts['eligible_rounds'] += d.eligible
                    placebo_counts['energy_changed_rounds'] += d.energy_changed
                    placebo_counts['placebo_changed_rounds'] += d.placebo_changed
                    placebo_counts['changed_requests'] += d.changed_requests
                    emit('placebo_round',now,eligible=d.eligible,energy_changed=d.energy_changed,
                         placebo_changed=d.placebo_changed,changed_requests=d.changed_requests)
                round_index += 1
                metrics.record_dispatch_round(time_s=now,assignments=len(proposal.assignments),
                    maximum_matches=proposal.maximum_matches,feasible_pairs=proposal.feasible_pairs)
                if not proposal.assignments:
                    break
                apply_round(vehicles,proposal,now_s=now)
                for a in proposal.assignments:
                    del pending[a.request.request_id]
                    emit('assignment',now,vehicle_id=a.vehicle_id,request_id=a.request.request_id)
                if not pending:
                    break
        for rid,r in tuple(pending.items()):
            if r.arrival_s+service.max_wait_s <= now:
                metrics.reject(rid,time_s=now); del pending[rid]
                emit('reject',now,request_id=rid)
        for v in vehicles:
            if v.vehicle_id not in active:
                schedule(v,now)
        while window_index*config.dispatch.window_s <= now:
            window_index += 1
        while urgent_index < len(urgent) and urgent[urgent_index] <= now:
            urgent_index += 1
        next_times = [horizon,window_index*config.dispatch.window_s]
        next_times.extend(a.end for a in active.values())
        if arrival_index < len(arrivals): next_times.append(arrivals[arrival_index].arrival_s)
        if urgent_index < len(urgent): next_times.append(urgent[urgent_index])
        next_times.extend(r.arrival_s+service.max_wait_s for r in pending.values())
        for v in vehicles:
            if v.vehicle_id not in active and v.status!='stranded' and v.params.aux_power_w > 0:
                # Wake idle vehicles when auxiliary draw reaches charge trigger.
                excess = v.soc_wh-v.params.battery_wh*charging_policy.trigger_fraction
                if excess > 1e-8:
                    trigger = now+excess*3600/v.params.aux_power_w
                    if trigger > now: next_times.append(trigger)
        nxt = min(next_times)
        if not nxt > now:
            raise SimulationError('event clock failed to advance')
        now = nxt
    result = metrics.summary(horizon_s=horizon,final_vehicles=vehicles)
    if result['unaccounted_vehicle_seconds'] > 1e-6*max(1,len(vehicles)):
        raise SimulationError('incomplete vehicle time accounting')
    result.update(engineering_only=True,runner_model=('node_event_stop_to_stop_v1' if dynamic else 'node_event_constant_speed_v1'),
                  completed_charge_sessions=completed_charges,partial_charge_sessions=partial_charges,
                  stranded_vehicles=sum(v.status=='stranded' for v in vehicles),
                  prediction_scope='executed_full_road_edges_net_demand',
                  requests_outside_horizon=len(rs)-len(arrivals),
                  charging_policy={'driving_wh_per_km':charging_policy.driving_wh_per_km,
                      'trigger_fraction':charging_policy.trigger_fraction,
                      'target_fraction':charging_policy.target_fraction})
    if dynamic:
        a,b,step = network.motion_parameters
        result['motion_policy'] = dict(accel_mps2=a,brake_mps2=b,max_step_s=step,stop_at_every_node=True)
    if information_policy is not None:
        result['information_policy'] = information_policy.metadata()
        # Separate identity for the opt-in information intervention. The legacy
        # config fingerprint does not encode external policy/network arguments.
        import hashlib, json
        result['information_fingerprint'] = hashlib.sha256(json.dumps(
            {'config':config.fingerprint(), 'policy':information_policy.metadata()},
            sort_keys=True, separators=(',',':'), allow_nan=False).encode()).hexdigest()
    if placebo_policy is not None:
        import hashlib, json
        eligible = placebo_counts['eligible_rounds']
        placebo_counts['eligible_change_rate'] = ((placebo_counts['energy_changed_rounds'] +
            placebo_counts['placebo_changed_rounds'])/eligible if eligible else None)
        result['placebo_policy'] = placebo_policy.metadata()
        result['placebo_baseline_dispatch'] = asdict(config.dispatch)
        result['placebo_diagnostics'] = placebo_counts
        result['placebo_fingerprint'] = hashlib.sha256(json.dumps(
            {'config': config.fingerprint(), 'information': result.get('information_policy'),
             'placebo': placebo_policy.metadata()}, sort_keys=True, separators=(',',':'),
            allow_nan=False).encode()).hexdigest()
    return SimulationResult(result,tuple(events),tuple(positions))
