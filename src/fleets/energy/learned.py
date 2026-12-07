"""Portable eVED block-summary ridge predictor. Ranking only, never SOC mutation."""
from dataclasses import dataclass
import hashlib, json, math
from pathlib import Path
import numpy as np
from fleets.energy.predictor import DistanceGradePredictor

VERSION = 'eved_block_ridge_v1'
PHYS_FIELDS = ('mass_empty_kg','passenger_mass_kg','c_rr','rho_air','c_d','frontal_area_m2','eta_drive','eta_regen','regen_power_max_w','aux_power_w','rotational_mass_factor')

def features(distance, duration, grade):
    d,t,g=map(float,(distance,duration,grade))
    if not all(map(math.isfinite,(d,t,g))) or d<0 or t<=0: raise ValueError('invalid summary geometry')
    v=d/t
    return np.array([v, v*v, v*v*v, v*max(g,0), v*min(g,0), math.log1p(t)],dtype=float)

def design(z, degree):
    z=np.asarray(z,dtype=float)
    if degree==1: return z
    if degree!=2: raise ValueError('invalid degree')
    return np.concatenate([z, np.stack([z[...,i]*z[...,j] for i in range(z.shape[-1]) for j in range(i,z.shape[-1])],axis=-1)],axis=-1)

@dataclass(frozen=True)
class LearnedModel:
    degree: int
    alpha: float
    center: tuple
    scale: tuple
    lower: tuple
    upper: tuple
    intercept_w: float
    coefficients_w: tuple
    nominal: tuple
    reference_speed_mps: float=10.0

    def __post_init__(self):
        if self.degree not in (1,2) or self.alpha<=0 or self.reference_speed_mps<=0: raise ValueError('invalid model settings')
        for a in (self.center,self.scale,self.lower,self.upper):
            if len(a)!=6 or not all(map(math.isfinite,a)): raise ValueError('invalid feature transform')
        if any(s<=0 for s in self.scale) or any(l>h for l,h in zip(self.lower,self.upper)): raise ValueError('invalid feature range')
        if len(self.coefficients_w)!=(6 if self.degree==1 else 27) or not all(map(math.isfinite,(*self.coefficients_w,self.intercept_w,self.alpha,self.reference_speed_mps))): raise ValueError('invalid coefficients')
        if len(self.nominal)!=len(PHYS_FIELDS) or not all(map(math.isfinite,self.nominal)): raise ValueError('invalid nominal params')

    def correction(self,d,t,g):
        """Return signed Wh correction and support flag; fallback outside training range."""
        f=features(d,t,g)
        if np.any(f<np.array(self.lower)-1e-9) or np.any(f>np.array(self.upper)+1e-9): return 0.,False
        z=design((f-self.center)/self.scale,self.degree)
        wh=float((self.intercept_w+z@self.coefficients_w)*t/3600)
        if not math.isfinite(wh): raise ValueError('nonfinite prediction')
        return wh,True

    def artifact(self):
        from dataclasses import asdict
        return {'version':VERSION,'model':asdict(self),'target':'measured_net_terminal_Wh_minus_distance_grade_baseline_Wh','support':'training_feature_min_max_box; baseline fallback'}

    @classmethod
    def from_artifact(cls,obj):
        if obj.get('version')!=VERSION or obj.get('target')!='measured_net_terminal_Wh_minus_distance_grade_baseline_Wh': raise ValueError('unsupported model artifact')
        fields=dict(obj['model'])
        for name in ('center','scale','lower','upper','coefficients_w','nominal'): fields[name]=tuple(fields[name])
        return cls(**fields)

    def edge_predictor(self, params):
        if tuple(getattr(params,k) for k in PHYS_FIELDS)!=self.nominal: raise ValueError('learned predictor requires nominal energy parameters; transfer not validated')
        base=DistanceGradePredictor(reference_speed_mps=self.reference_speed_mps)
        def estimate(vehicle,segment,load):
            b=base.predict_segment(vehicle,distance_m=segment.distance_m,grade=segment.grade,passenger_count=load).predicted_energy_wh
            if segment.grade is None: return b
            c,_=self.correction(segment.distance_m,segment.travel_time_s,segment.grade)
            # Same learned empty-vehicle correction for all loads; baseline provides
            # unvalidated physics-only incremental load correction.
            return b+c
        return estimate

def load_model(path,expected_sha256):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_sha256: raise ValueError('learned model checksum mismatch')
    return LearnedModel.from_artifact(json.loads(raw))
