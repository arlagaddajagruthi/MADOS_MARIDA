"""Load a PyTorch .pth state_dict into NumPy arrays without torch installed.
Handles the zip-based serialization format (torch >= 1.6)."""
import zipfile, pickle, collections, numpy as np

_DT = {'FloatStorage': np.float32, 'DoubleStorage': np.float64, 'HalfStorage': np.float16,
       'LongStorage': np.int64, 'IntStorage': np.int32, 'BoolStorage': np.bool_,
       'ByteStorage': np.uint8, 'CharStorage': np.int8, 'ShortStorage': np.int16,
       'BFloat16Storage': None}

class _Storage:
    def __init__(self, name): self.name = name

def _rebuild_tensor_v2(storage, offset, size, stride, requires_grad=False, hooks=None, *a):
    arr, = storage
    itemsize = arr.itemsize
    if len(size) == 0:
        return arr[offset].copy()
    return np.lib.stride_tricks.as_strided(arr[offset:], shape=tuple(size),
                                           strides=tuple(s * itemsize for s in stride)).copy()

def _rebuild_parameter(data, requires_grad, backward_hooks, *a):
    return data

def load_pth(path):
    zf = zipfile.ZipFile(path)
    names = zf.namelist()
    prefix = names[0].split('/')[0]
    cache = {}

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod == 'torch._utils' and name == '_rebuild_tensor_v2': return _rebuild_tensor_v2
            if mod == 'torch._utils' and name == '_rebuild_parameter': return _rebuild_parameter
            if mod == 'torch' and name in _DT: return _Storage(name)
            if mod == 'collections' and name == 'OrderedDict': return collections.OrderedDict
            raise pickle.UnpicklingError(f'blocked global {mod}.{name}')
        def persistent_load(self, pid):
            _, stype, key, loc, numel = pid
            if key not in cache:
                dt = _DT[stype.name]
                buf = zf.read(f'{prefix}/data/{key}')
                cache[key] = np.frombuffer(buf, dtype=dt)
            return (cache[key],)
    with zf.open(f'{prefix}/data.pkl') as f:
        return U(f).load()
