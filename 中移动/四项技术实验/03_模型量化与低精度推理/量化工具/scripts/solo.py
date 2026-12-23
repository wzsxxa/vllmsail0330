"""Split by zero-based input ordinal. Each stream submits one request at a time."""
import os
def selected():
    z=os.getenv('SOLO','')
    if not z:return 0,1
    i,n=map(int,z.split('/'))
    if not(0<=i<n):raise ValueError('shard must be in [0,n)')
    return i,n
def items(data):
    i,n=selected()
    return data[i::n]
def concurrency(original):
    return 1 if os.getenv('SOLO')else original
