"""C ABI bindings for the Love core, using the generated voice.h."""
import resource_guard
resource_guard.enter()
import ctypes as ct
import numpy as np
lib=ct.CDLL(str(resource_guard.voice_library()))
u=ct.c_uint64
i=ct.c_int32
f=ct.c_float
p=np.ctypeslib.ndpointer(dtype=np.float32,flags=('C_CONTIGUOUS','ALIGNED'))
buf=[p,ct.c_size_t]
def bind(symbol,args,result=i):
    fn=getattr(lib,'voice_'+symbol)
    fn.argtypes=args
    fn.restype=result
    def call(*args):
        raw=[]
        for arg in args:
            if isinstance(arg,np.ndarray):raw.extend((arg,arg.size))
            else:raw.append(arg)
        status=fn(*raw)
        code=lib.blood_last_trap_code()
        if code:raise RuntimeError(f'Love trap {code} in {symbol}')
        return status
    return call

_normalize=bind('normalize',buf)
_add=bind('add',buf+buf+[u,f])
_rank=bind('rank',buf+buf+[u,i]+buf)
_route=bind('route',buf+buf+buf)
enrollable=bind('enrollable',buf+[u])
keep=bind('keep',[u,i,u],u)
resolve=bind('resolve',[i,i]+buf+buf)
WHY=['error','accepted','below_threshold','ambiguous','disagreement','short','empty_gallery']
ROUTES=['error','single','overlap','quiet','pending','turn']
STATS=['speech','overlap','tail_speech','tail_overlap','rms','cut_samples','dominant_tail']

def template(a,b):
    q=np.concatenate((a,b)).astype('f',copy=False)
    if _normalize(q)!=1:raise ValueError('invalid embedding')
    return q
def add(center,q,count,minimum=0.40):
    t=center.copy()
    result=_add(t,q,count,minimum)
    if result==-1:raise ValueError('inconsistent sample, enrollment cancelled')
    if result!=1:raise ValueError('invalid voiceprint')
    return t
def rank(db,q,ms,split=False):
    trace=np.zeros(12,'f')
    status=_rank(db,q,ms,split,trace)
    if not status:raise ValueError('invalid gallery or query')
    return status,trace
def route(pcm,probs):
    stats=np.zeros(7,'f')
    status=_route(probs,pcm,stats)
    if not status:raise ValueError('invalid segmentation')
    return status,stats
def fields(result,labels):
    status,t=result
    picks=[{'id':labels[int(t[2*j])],'similarity_pct':round(float(t[2*j+1])*100,2)} for j in range(min(3,len(labels)))]
    return dict(identity=picks[0]['id'] if status==1 else None, reason=WHY[status], nearest=picks,
                threshold=round(float(t[6]),4),margin=round(float(t[7]),4) if len(labels)>1 else None,
                min_margin=round(float(t[10]),4),cam=round(float(t[8]),4),red=round(float(t[9]),4),agree=bool(t[11]))
_streak=bind('streak',buf+buf+buf+[u])
def streak(hits,prev,rows):
    new=np.zeros(8,'f')
    traces=np.array([x[1] for x in hits],dtype='f')
    flags=_streak(traces,prev,new,rows)
    if flags<0:raise ValueError('invalid evidence state')
    return flags,new
history=bind('history',[u,u,i],u)
fading=bind("fading",buf+[i])

_count=bind('live_count',[i]+buf+buf+buf+[i,i]+buf)
offer=bind('offer',[i,u]+buf+[i]+buf)
same_track=bind('same_track',buf+[i,i,i])
track_evidence=bind('track_evidence',buf)
def count(kind,stats,xs,lanes):
    empty=np.empty(0,'f')
    a,b=xs if len(xs)==2 else (empty,empty)
    identified=sum(l['identity'] is not None for l in lanes)
    dup=any(l['reason']=='duplicate' for l in lanes)
    detail=np.zeros(4,'f')
    n=_count(kind,stats,a,b,identified,int(dup),detail)
    if n<0:raise ValueError('invalid activity')
    return n,detail
wait_for_gap=bind('wait_for_gap',buf)
coordinates=bind("coordinates",buf*4)
revisit=bind("revisit",buf+[i]*5)
new_person=bind("new_person",[i,i,i,i,f,i])
ambience=bind("ambience",buf+[f,i]+buf)
def context(x,speech,sensitivity,state):
    # Side channel only. Never feeds the encoder, route, named identity or gallery.
    base=dict(available=False,adjusted=speech,background=None,sensitivity=sensitivity)
    if sensitivity<0:return base
    try:
        if ambience(x,speech,sensitivity,state) or not np.isfinite(state).all() or not 0<=state[6]<=1 or not 0<=state[7]<=1:
            raise ValueError('unavailable')
        return dict(available=True,sensitivity=sensitivity,background=round(float(state[7]),4),
          adjusted=round(float(state[6]),5),floor_db=round(20*np.log10(max(1.e-6,float(state[0]))),1),
          cv=round(float(state[3]),4),zcr=round(float(state[4]),4))
    except Exception:
        state.fill(0)
        return base
overlap_support=bind('overlap_support',[f,f,f]+buf)
room_vote=bind('room_vote',buf*3)
_pair_best=bind("pair_best",buf+buf)
def pair_guess(event):
    if len(event['lanes'])!=2:return
    names={};scores=np.full((2,3,2),-1,'f');out=np.zeros(3,'f')
    for i,l in enumerate(event['lanes']):
        for j,pick in enumerate(l['nearest'][:3]):
            scores[i,j]=(names.setdefault(pick['id'],len(names)),pick['similarity_pct'])
    if _pair_best(scores,out):
        event['pair_hypothesis']=[l['nearest'][int(out[i])] for i,l in enumerate(event['lanes'])]

# Session-only decisions, compiled from core/context.blood and core/near.blood.
local_reference=bind('local_reference',buf*3)
local_update=bind('local_update',buf*2+[i,i,f])
membership=bind('membership',buf*4)
near_review=bind('near_review',buf+[f,f]+buf)
