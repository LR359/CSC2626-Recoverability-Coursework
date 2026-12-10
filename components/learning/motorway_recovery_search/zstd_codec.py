"""Tiny lossless libzstd adapter; no Python-version-specific wheel required."""
import ctypes,ctypes.util,io
def library():
 z=ctypes.CDLL(ctypes.util.find_library('zstd') or 'libzstd.so.1')
 for name,args,ret in [('ZSTD_compressBound',[ctypes.c_size_t],ctypes.c_size_t),('ZSTD_compress',[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int],ctypes.c_size_t),('ZSTD_getFrameContentSize',[ctypes.c_void_p,ctypes.c_size_t],ctypes.c_ulonglong),('ZSTD_decompress',[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t],ctypes.c_size_t),('ZSTD_isError',[ctypes.c_size_t],ctypes.c_uint)]:
  f=getattr(z,name);f.argtypes=args;f.restype=ret
 return z
def encode(data):
 z=library();out=ctypes.create_string_buffer(z.ZSTD_compressBound(len(data)));n=z.ZSTD_compress(out,len(out),data,len(data),9);assert not z.ZSTD_isError(n);return out.raw[:n]
def decode(data):
 z=library();n=z.ZSTD_getFrameContentSize(data,len(data));assert n<2**31,'Missing or unreasonable trace content size';out=ctypes.create_string_buffer(n);actual=z.ZSTD_decompress(out,n,data,len(data));assert actual==n and not z.ZSTD_isError(actual);return out.raw
def open_file(path,mode='rt'):
 f=io.BytesIO(decode(path.read_bytes()));return f if mode=='rb' else io.TextIOWrapper(f,encoding='utf-8')
