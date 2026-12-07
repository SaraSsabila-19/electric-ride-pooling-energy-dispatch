import unittest
from dataclasses import replace
import networkx as nx
from fleets.runner import run_simulation, SimulationError
from fleets.state import FleetState
from fleets.network import RoadNetwork
from fleets.charging import ChargingStation, ChargingPolicy
from fleets.dispatch.insertion import RideRequest
from test_config import make_config
from test_vehicle import make_vehicle


class RunnerTests(unittest.TestCase):
    def setUp(self):
        g=nx.DiGraph()
        for i in range(4): g.add_node(i,x=i*.001,y=0,elevation=0)
        for i in range(3):
            g.add_edge(i,i+1,length=100,maxspeed=36)
            g.add_edge(i+1,i,length=100,maxspeed=36)
        self.net=RoadNetwork(g)
        c=make_config()
        self.c=replace(c, service=replace(c.service,max_wait_s=100,max_ride_factor=10,max_extra_ride_s=100,board_dwell_s=2,alight_dwell_s=3),
                       dispatch=replace(c.dispatch,algorithm='hungarian'))
        self.policy=ChargingPolicy(250,.25,.8)
        self.stations=[ChargingStation(0,36000,.9)]

    def run_case(self, rs=(), horizon=100, soc=50000, node=0, config=None, **kw):
        c=config or self.c
        fleet=FleetState(c.seed,[make_vehicle(node=node,home_node=0,soc_wh=soc,params=c.vehicle)])
        k=dict(horizon_s=horizon,stations=self.stations,charging_policy=self.policy,trace=True); k.update(kw)
        result=run_simulation(c,fleet,self.net,rs,**k)
        self.assertAlmostEqual(result.summary['unaccounted_vehicle_seconds'],0)
        self.assertAlmostEqual(result.summary['initial_battery_wh']+result.summary['battery_added_wh']-result.summary['battery_net_depletion_wh'],result.summary['final_battery_wh'])
        return result,fleet.get_vehicle('V1')

    def test_idle(self):
        r,v=self.run_case()
        self.assertAlmostEqual(r.summary['auxiliary_wh'],500*100/3600)
        self.assertEqual(r.summary['stationary_vehicle_seconds'],100)

    def test_single_request(self):
        r,v=self.run_case([RideRequest('r',1,3,0,True)])
        s=r.summary
        self.assertEqual((s['completed'],s['requests'],v.node),(1,1,3))
        self.assertAlmostEqual(s['vehicle_km'],.3)
        self.assertAlmostEqual(s['passenger_km'],.2)
        self.assertAlmostEqual(s['wait_s_picked']['mean'],12)
        self.assertAlmostEqual(s['ride_s_completed']['mean'],20)
        self.assertEqual(s['prediction_n'],3)
        self.assertAlmostEqual(s['prediction_mae_wh'],0)

    def test_pooling(self):
        r,v=self.run_case([RideRequest('r',0,3,0,True),RideRequest('s',0,3,0,True)])
        self.assertEqual(r.summary['completed'],2)
        self.assertEqual(r.summary['pooled_completed'],2)
        self.assertAlmostEqual(r.summary['pooled_vehicle_km'],.3)

    def test_no_consent(self):
        r,v=self.run_case([RideRequest('r',0,3,0,False),RideRequest('s',0,3,0,True)],horizon=150)
        self.assertEqual(r.summary['completed'],2)
        self.assertEqual(r.summary['pooled_completed'],0)

    def test_arrival_mid_edge_locked(self):
        r,v=self.run_case([RideRequest('r',0,3,0,True),RideRequest('s',1,3,5,True)])
        a=[e for e in r.events if e['kind']=='assignment' and e['request_id']=='s']
        self.assertEqual(len(a),1)
        self.assertEqual(a[0]['time_s'],12)
        self.assertEqual(r.summary['completed'],2)

    def test_partial_motion(self):
        r,v=self.run_case([RideRequest('r',0,3,0,True)],horizon=7)
        self.assertEqual(r.summary['onboard_at_end'],1)
        self.assertAlmostEqual(r.summary['vehicle_km'],.05)
        self.assertEqual(v.node,0)
        self.assertEqual(r.terminal_positions[0]['fraction'],.5)
        self.assertEqual(r.summary['prediction_n'],0)

    def test_partial_boarding(self):
        r,v=self.run_case([RideRequest('r',0,3,0,True)],horizon=1)
        self.assertEqual(r.summary['picked_up'],0)
        self.assertEqual(r.summary['unpicked_at_end'],1)
        self.assertAlmostEqual(r.summary['stationary_vehicle_seconds'],1)

    def test_charge_complete(self):
        r,v=self.run_case(soc=15000,horizon=4000)
        self.assertEqual(r.summary['completed_charge_sessions'],1)
        self.assertEqual(r.summary['partial_charge_sessions'],0)
        self.assertAlmostEqual(r.summary['battery_added_wh'],33000)
        self.assertAlmostEqual(r.summary['grid_charging_wh'],33000/.9)

    def test_partial_charge(self):
        r,v=self.run_case(soc=15000,horizon=10)
        self.assertEqual(r.summary['completed_charge_sessions'],0)
        self.assertEqual(r.summary['partial_charge_sessions'],1)
        self.assertAlmostEqual(r.summary['grid_charging_wh'],100)
        self.assertAlmostEqual(v.soc_wh,15090)
        self.assertEqual(v.status,'charging')

    def test_charge_relocation(self):
        r,v=self.run_case(soc=15000,node=2,horizon=100)
        self.assertEqual(v.node,0)
        self.assertAlmostEqual(r.summary['empty_vehicle_km'],.2)
        self.assertAlmostEqual(r.summary['charging_vehicle_seconds'],80)

    def test_stranded(self):
        r,v=self.run_case(soc=10000)
        self.assertEqual(r.summary['stranded_vehicles'],1)
        self.assertEqual(v.soc_wh,10000)

    def test_idle_trigger(self):
        r,v=self.run_case(soc=15001,horizon=10)
        e=next(e for e in r.events if e['kind']=='charge_start')
        self.assertAlmostEqual(e['time_s'],7.2)
        self.assertAlmostEqual(r.summary['charging_vehicle_seconds'],2.8)

    def test_rejection(self):
        r,v=self.run_case([RideRequest('r',0,3,0,True)],soc=15000,horizon=150)
        self.assertEqual(r.summary['rejected'],1)
        self.assertEqual(r.summary['completed'],0)

    def test_future_outside_horizon(self):
        r,v=self.run_case([RideRequest('r',0,3,100,True)])
        self.assertEqual(r.summary['requests'],0)
        self.assertEqual(r.summary['requests_outside_horizon'],1)

    def test_zero_dwell_same_node(self):
        c=replace(self.c,service=replace(self.c.service,board_dwell_s=0,alight_dwell_s=0))
        r,v=self.run_case([RideRequest('r',0,0,0,True)],config=c)
        self.assertEqual(r.summary['completed'],1)
        self.assertEqual(r.summary['vehicle_km'],0)

    def test_repeatability(self):
        rs=[RideRequest('r',0,3,0,True),RideRequest('s',1,2,5,True)]
        r,_=self.run_case(rs); s,_=self.run_case(rs)
        self.assertEqual(r,s)

    def test_nonzero_residual_rejected(self):
        c=replace(self.c,energy=replace(self.c.energy,error_scale=1))
        with self.assertRaisesRegex(ValueError,'deterministic'):
            self.run_case(config=c)

    def test_invalid_clock(self):
        with self.assertRaisesRegex(ValueError,'event clock'):
            self.run_case(config=replace(self.c,clock='fixed'))

    def test_deficit_fails_closed(self):
        # Underestimated reserve screen permits a very steep road; actual energy cannot cover it.
        g=nx.DiGraph()
        g.add_node(0,x=0,y=0,elevation=0); g.add_node(1,x=.001,y=0,elevation=100)
        g.add_edge(0,1,length=100,maxspeed=36); g.add_edge(1,0,length=100,maxspeed=36)
        # Huge long uphill at 100% grade, combined with artificially tiny battery.
        self.net=RoadNetwork(g)
        c=replace(self.c,vehicle=replace(self.c.vehicle,battery_wh=100,reserve_fraction=.1))
        with self.assertRaisesRegex(SimulationError,'motion energy deficit'):
            self.run_case([RideRequest('r',0,1,0,True)],soc=80,config=c,charging_policy=ChargingPolicy(1,.2,.8))

    def test_no_trace_same_summary(self):
        rs=[RideRequest('r',0,3,0,True)]
        a,_=self.run_case(rs); b,_=self.run_case(rs,trace=False)
        self.assertEqual(a.summary,b.summary)
        self.assertEqual(b.events,())

    def test_dropoff_at_horizon(self):
        r,v=self.run_case([RideRequest('r',0,3,0,True)],horizon=32)
        self.assertEqual(r.summary['completed'],1)
        self.assertEqual(r.summary['onboard_at_end'],0)
        self.assertEqual(v.node,3)

    def test_deadline_at_horizon(self):
        r,v=self.run_case([RideRequest('r',0,3,0,True)],soc=15000,horizon=100)
        self.assertEqual(r.summary['rejected'],1)

    def test_partial_alighting(self):
        r,v=self.run_case([RideRequest('r',0,3,0,True)],horizon=33)
        self.assertEqual(r.summary['completed'],1)
        self.assertAlmostEqual(r.summary['stationary_vehicle_seconds'],3)
        self.assertEqual(v.status,'alighting')

    def test_two_vehicles(self):
        rs=[RideRequest('r',0,1,0,True),RideRequest('s',3,2,0,True)]
        c=self.c
        fleet=FleetState(c.seed,[make_vehicle(vehicle_id='a',node=0,home_node=0,params=c.vehicle),
                                make_vehicle(vehicle_id='b',node=3,home_node=3,params=c.vehicle)])
        result=run_simulation(c,fleet,self.net,rs,horizon_s=100,stations=self.stations,charging_policy=self.policy,trace=True)
        self.assertEqual(result.summary['completed'],2)
        self.assertEqual(result.summary['unaccounted_vehicle_seconds'],0)
        self.assertEqual({(e['vehicle_id'],e['request_id']) for e in result.events if e['kind']=='assignment'}, {('a','r'),('b','s')})

    def test_time_ride_objective(self):
        c=replace(self.c,dispatch=replace(self.c.dispatch,objective='time_ride',beta_ride=1))
        r,_=self.run_case([RideRequest('r',0,3,0,True)],config=c)
        self.assertEqual(r.summary['completed'],1)

    def test_energy_objective(self):
        c=replace(self.c,dispatch=replace(self.c.dispatch,objective='energy_weighted',alpha=1))
        r,_=self.run_case([RideRequest('r',0,3,0,True)],config=c)
        self.assertEqual(r.summary['completed'],1)
