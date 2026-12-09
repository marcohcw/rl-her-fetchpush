# Minimal single-process stand-in for mpi4py (size 1, rank 0). With one process every collective is the identity,
# so baselines' HER code behaves exactly as with `mpirun -np 1`.
import numpy as np
class _Op: pass
class _Comm:
    def Get_rank(self): return 0
    def Get_size(self): return 1
    def Bcast(self, buf, root=0): pass
    def bcast(self, obj, root=0): return obj
    def allreduce(self, obj, op=None): return obj
    def Allreduce(self, sendbuf, recvbuf, op=None): np.copyto(recvbuf, sendbuf)
    def Barrier(self): pass
    def allgather(self, obj): return [obj]
    def gather(self, obj, root=0): return [obj]
class _MPI:
    COMM_WORLD = _Comm(); SUM = _Op(); MAX = _Op(); MIN = _Op(); IN_PLACE = None
    @staticmethod
    def Get_library_version(): return "stub"
MPI = _MPI()
