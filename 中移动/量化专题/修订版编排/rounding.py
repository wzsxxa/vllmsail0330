"""Independent CPU verification of the rescaling order in §16.8.
No external dependencies. Print all differing cases for the specified sweep.
"""
from struct import pack,unpack
def asfloat(x,format):
    return unpack('>'+format, pack('>'+format,x))[0]
def fp32(x):
    return asfloat(x,'f')
def fp16(x):
    return asfloat(x,'e')
def bf16(x):
    # This experiment uses finite nonnegative inputs within the normal range.
    val=unpack('>I',pack('>f',x))[0]
    rounded=(val+0x7fff+((val>>16)&1)) & 0xffff0000
    return unpack('>f',pack('>I',rounded))[0]
def sweep():
    sx=fp32(1/127)
    sw=fp16(fp32(1/127))
    changes=[]
    for value in range(1,524289):
        ordered=fp32(fp32(value*sx)*sw)
        merged=fp32(value*fp32(sx*sw))
        if bf16(ordered)!=bf16(merged):
            changes.append([value,ordered,merged,bf16(ordered),bf16(merged)])
    return sx,sw,changes
if __name__=='__main__':
    import json
    sx,sw,changes=sweep()
    print(json.dumps(dict(input_scale=sx,weight_scale=sw,count=524288,
                          fields=['dot','ordered_fp32','merged_fp32','ordered_bf16','merged_bf16'],
                          differences=changes),indent=2))
