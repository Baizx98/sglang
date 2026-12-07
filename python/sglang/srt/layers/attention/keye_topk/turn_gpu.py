"""Exact online ranking and raw UVA row copies for the opt-in Keye HostStore."""

import triton
import triton.language as tl
import torch


@triton.jit
def invalidate(Ids, Map, SlotIds, N: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    row = tl.load(Ids+lane,lane<N,0)
    slot = tl.load(Map+row,lane<N,-1)
    tl.store(Map+row,-1,lane<N)
    tl.store(SlotIds+slot,-1,(lane<N)&(slot>=0))


@triton.jit
def copy_rows(HostK, HostV, PoolK, PoolV, Src, Dst, N,
              WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    lane=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    row=tl.load(Src+lane,lane<N,-1)
    slot=tl.load(Dst+lane,lane<N,-1)
    col=tl.arange(0,WIDTH)[None,:]
    host=row[:,None]*WIDTH+col
    out=slot[:,None]*WIDTH+col
    q=((lane<N)&(row>=0))[:,None]
    tl.store(PoolK+out,tl.load(HostK+host,q,0),q)
    tl.store(PoolV+out,tl.load(HostV+host,q,0),q)


@triton.jit
def count_groups(SlotIds, Last, Owner, Paused, Bins, Groups, N, Tick,
                 NB: tl.constexpr, SLEEP: tl.constexpr, BLOCK: tl.constexpr, CLAIMS: tl.constexpr=False):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    row=tl.load(SlotIds+i,i<N,-1)
    t=tl.load(Last+i,(i<N)&(row>=0),-1)
    valid=(row>=0)&(t>=0)
    age=Tick-t
    # Every four effective ages have four active ranks and one paused rank.
    # The paused rank wins the real-last-use tie at effective age 4a+3.
    group=5*(age//4)+age%4+(age%4==3).to(tl.int32)
    if SLEEP:
        if CLAIMS:
            claimant=tl.load(Owner+i,valid,0).to(tl.int32)
            idle=(claimant & Paused)==0
        else:
            who=tl.load(Owner+row,valid,0).to(tl.int32)
            idle=tl.load(Paused+who,valid,0).to(tl.int1)
        group=tl.where(idle,5*age+3,group)
    tl.store(Groups+i,tl.where(valid,group,NB),i<N)
    hist=tl.histogram(group,NB,mask=valid)
    tl.atomic_add(Bins+tl.arange(0,NB),hist,hist>0,sem="relaxed")


@triton.jit
def group_cut(Bins, Cut, Tied, RetireCount, Capacity, NB: tl.constexpr, Misses=None):
    if Misses is not None:
        Capacity -= tl.load(Misses)
    b=tl.arange(0,NB)
    hist=tl.load(Bins+b)
    cumulative=tl.cumsum(hist,axis=0)
    cut=tl.min(tl.where(cumulative>=Capacity,b,NB),axis=0)
    less=tl.sum(tl.where(b<cut,hist,0),axis=0)
    tl.store(Cut,cut)
    tl.store(Tied,Capacity-less)
    tl.store(Bins+b,0)
    tl.store(RetireCount,0)


@triton.jit
def count_ids(SlotIds, Groups, Cut, IdBins, N, GROUP_BINS: tl.constexpr,
              ID_BINS: tl.constexpr, RADIX: tl.constexpr, BLOCK: tl.constexpr):
    cutoff=tl.load(Cut)
    if cutoff<GROUP_BINS:
        i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
        row=tl.load(SlotIds+i,i<N,-1)
        group=tl.load(Groups+i,i<N,GROUP_BINS)
        hist=tl.histogram(row//RADIX,ID_BINS,mask=(row>=0)&(group==cutoff)&(i<N))
        tl.atomic_add(IdBins+tl.arange(0,ID_BINS),hist,hist>0,sem="relaxed")


@triton.jit
def exact_cut(Map, Groups, Cut, Tied, IdBins, CutId, NROWS,
              GROUP_BINS: tl.constexpr, ID_BINS: tl.constexpr, RADIX: tl.constexpr):
    cutoff=tl.load(Cut)
    idcut=-1
    if cutoff<GROUP_BINS:
        b=tl.arange(0,ID_BINS)
        counts=tl.load(IdBins+b)
        reverse=tl.sum(counts,axis=0)-tl.cumsum(counts,axis=0)
        num=tl.load(Tied)
        # Greatest row ID wins, so search the nonempty reverse prefix.
        # Locate the last included ID bin, not the largest included ID bin.
        bucket=tl.min(tl.where((reverse<num)&(counts>0),b,ID_BINS),axis=0)
        after=tl.sum(tl.where(b>bucket,counts,0),axis=0)
        row=bucket*RADIX+tl.arange(0,RADIX)
        slot=tl.load(Map+row,row<NROWS,-1)
        group=tl.load(Groups+slot,slot>=0,GROUP_BINS)
        tied=group==cutoff
        later=tl.sum(tied.to(tl.int32),axis=0)-tl.cumsum(tied.to(tl.int32),axis=0)
        idcut=tl.min(tl.where(tied&(later<num-after),row,NROWS),axis=0)
        tl.store(IdBins+b,0)
    tl.store(CutId,idcut)


@triton.jit
def commit(SlotIds, Groups, Map, Cut, CutId, Free, FreeCount, N,
           NB: tl.constexpr, BLOCK: tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    row=tl.load(SlotIds+i,i<N,-1)
    group=tl.load(Groups+i,i<N,NB)
    cut=tl.load(Cut)
    idcut=tl.load(CutId)
    keep=(group<cut)|((group==cut)&(cut<NB)&(row>=idcut))
    remove=(i<N)&~keep
    tl.store(Map+row,-1,remove&(row>=0))
    tl.store(SlotIds+i,-1,remove)
    count=tl.sum(remove.to(tl.int32),axis=0)
    rank=tl.cumsum(remove.to(tl.int32),axis=0)-1
    end=tl.atomic_add(FreeCount,count,sem="relaxed")
    tl.store(Free+end+rank,i,remove)


@triton.jit
def reserve_live(Ids, Free, Map, SlotIds, Last, Claims, Outputs, Src, Dst, N,
                 NROWS: tl.constexpr, BASE: tl.constexpr, BLOCK: tl.constexpr):
    lane=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    row=tl.load(Ids+lane,lane<N,-1)
    real=(lane<N)&(row>=0)
    new=tl.load(Free+BASE+lane,real,-1)
    # The extra entry is never a valid host slot. Its negative sentinel
    # other than -1 makes masked lanes safe for the unmasked CUDA CAS.
    empty=tl.full((BLOCK,),-1,tl.int32)
    prior=tl.atomic_cas(Map+tl.where(real,row,NROWS),empty,new,sem="relaxed")
    miss=real&(prior==-1)
    place=tl.where(miss,new,prior)
    tl.store(SlotIds+new,row,miss)
    tl.store(Last+new,-1,miss)
    tl.store(Claims+new,0,miss)
    tl.store(Outputs+lane,tl.where(real,place,-1),lane<N)
    tl.store(Src+lane,tl.where(miss,row,-1),lane<N)
    tl.store(Dst+lane,place,lane<N)


@triton.jit
def touch_live(Slots, Owners, Claims, Last, N, Tick, TOPK: tl.constexpr, BLOCK: tl.constexpr):
    lane=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    slot=tl.load(Slots+lane,lane<N,-1)
    valid=(lane<N)&(slot>=0)
    owner=tl.load(Owners+lane//TOPK,valid,0)
    # Alias accesses agree on the last-use tick, and merge ownership.
    tl.atomic_or(Claims+slot,owner,valid,sem="relaxed")
    tl.atomic_xchg(Last+slot,Tick,valid,sem="relaxed")


class PinnedPointer:
    def __init__(self,tensor):
        if not tensor.is_pinned():
            raise ValueError("A live HostStore row buffer must be pinned")
        self.tensor=tensor
        self.dtype=tensor.dtype

    def data_ptr(self):
        return self.tensor.data_ptr()


class LiveCache:
    """Finite-window single-device cache for opt-in live A/B experiments."""

    def __init__(self,k,v,capacity,batch,width,max_ticks,device,sleep,*,defer_commit=False):
        self.width=width
        self.batch=batch
        self.sleep=sleep
        self.defer_commit = defer_commit
        self.pending_commit = None
        self.max_ticks=max_ticks
        self.tick=0
        self.rows=len(k)
        self.head_width=k[0].numel()
        self.group_bins=triton.next_power_of_2(5*max_ticks+4)
        self.id_bins=triton.next_power_of_2(triton.cdiv(self.rows,128))
        transient=batch*(2048+width)
        charged=4*(len(k)+1+5*(capacity+transient)+self.group_bins+self.id_bins+4+3*transient)
        row_bytes=k[0].numel()*k.element_size()*2
        self.capacity=capacity-triton.cdiv(charged,row_bytes)
        if self.capacity<=0:
            raise ValueError("Live turn metadata exceeds the layer cache budget")
        self.arena=self.capacity+transient
        self.host=(PinnedPointer(k),PinnedPointer(v))
        self.k=torch.empty((self.arena,*k.shape[1:]),dtype=k.dtype,device=device)
        self.v=torch.empty_like(self.k)
        self.map=torch.full((len(k)+1,),-1,dtype=torch.int32,device=device)
        self.map[-1]=-2
        self.slot_ids=torch.full((self.arena,),-1,dtype=torch.int32,device=device)
        self.last=torch.empty_like(self.slot_ids)
        self.claims=torch.empty_like(self.slot_ids)
        self.groups=torch.empty_like(self.slot_ids)
        self.free=torch.arange(self.arena,dtype=torch.int32,device=device)
        self.bins=torch.zeros(self.group_bins,dtype=torch.int32,device=device)
        self.id_hist=torch.zeros(self.id_bins,dtype=torch.int32,device=device)
        self.cut,self.tied,self.cutid,self.free_count=[
            torch.empty(1,dtype=torch.int32,device=device) for _ in range(4)]
        self.pref=self._transfer_buffers(batch*width,device)
        self.need=self._transfer_buffers(batch*2048,device)
        self.stream=torch.cuda.Stream(device=device) if width else None
        self.pending=None
        self.metadata_bytes=sum(x.nbytes for x in (
            self.map,self.slot_ids,self.last,self.claims,self.groups,self.free,
            self.bins,self.id_hist,self.cut,self.tied,self.cutid,self.free_count,*self.pref,*self.need
        ))

    @staticmethod
    def _transfer_buffers(n,device):
        return [torch.empty(n,dtype=torch.int32,device=device) for _ in range(3)]

    def invalidate(self,slots):
        invalidate[(triton.cdiv(slots.numel(),256),)](
            slots,self.map,self.slot_ids,slots.numel(),256)

    def _reserve(self,ids,buffers,base):
        n=ids.numel()
        out,src,dst=buffers
        reserve_live[(triton.cdiv(n,256),)](ids,self.free,self.map,self.slot_ids,self.last,
            self.claims,out,src,dst,n,self.rows,base,256)

    def _copy(self,n,buffers):
        _,src,dst=buffers
        copy_rows[(triton.cdiv(n,8),)](*self.host,self.k,self.v,src,dst,n,self.head_width,8)

    def issue(self,ids):
        if (self.pending is not None or self.pending_commit is not None
                or ids.numel() > self.batch*self.width):
            raise RuntimeError("Invalid pending live turn prefetch")
        self._reserve(ids,self.pref,0)
        origin=torch.cuda.current_stream()
        self.stream.wait_stream(origin)
        with torch.cuda.stream(self.stream):
            self._copy(ids.numel(),self.pref)
        self.pending=ids.numel()

    def stage(self,ids,owners,active,audit):
        if self.pending_commit is not None:
            raise RuntimeError("Previous live turn cache commit is still pending")
        if ids.shape[0]>self.batch or ids.shape[1]!=2048 or self.tick>=self.max_ticks:
            raise RuntimeError("Live turn cache exceeded its configured batch or tick budget")
        n=ids.numel()
        self._reserve(ids,self.need,self.batch*self.width)
        selected=self.need[0][:n]
        touch_live[(triton.cdiv(n,256),)](selected,owners,self.claims,self.last,n,self.tick,2048,256)
        self._copy(n,self.need)
        pref=self.pending
        if pref is not None:
            torch.cuda.current_stream().wait_stream(self.stream)
            self.pending=None
        if self.defer_commit:
            self.pending_commit = active
        else:
            self._commit(active)
        counts=None
        if audit:
            counts=(int((self.need[1][:n]>=0).sum()),int((self.pref[1][:pref]>=0).sum()) if pref else 0)
        return self.k,self.v,selected.reshape_as(ids),counts

    def finish_decode(self, completed):
        if self.pending_commit is None:
            raise RuntimeError("No staged live turn cache to commit")
        self._commit(self.pending_commit & ~completed)
        self.pending_commit = None

    def _commit(self, active):
        grid=(triton.cdiv(self.arena,512),)
        count_groups[grid](self.slot_ids,self.last,self.claims,active,self.bins,self.groups,self.arena,
                          self.tick,self.group_bins,self.sleep,512,CLAIMS=True)
        group_cut[(1,)](self.bins,self.cut,self.tied,self.free_count,self.capacity,self.group_bins)
        count_ids[grid](self.slot_ids,self.groups,self.cut,self.id_hist,self.arena,
                        self.group_bins,self.id_bins,128,512)
        exact_cut[(1,)](self.map,self.groups,self.cut,self.tied,self.id_hist,self.cutid,self.rows,
                        self.group_bins,self.id_bins,128)
        commit[grid](self.slot_ids,self.groups,self.map,self.cut,self.cutid,self.free,self.free_count,
                     self.arena,self.group_bins,512)
        self.tick+=1
