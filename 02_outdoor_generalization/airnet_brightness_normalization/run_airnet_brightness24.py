TARGET=0.310
def mean_y(a):
 import numpy as np
 return float(a.mean((0,1),dtype=np.float64)@np.array([.299,.587,.114])/255)

def darken(a,target=TARGET):
 import numpy as np
 y=mean_y(a)
 if y<target:raise ValueError('Image below target: refuse automatic brightening')
 if y<=0:raise ValueError('Black input')
 gain=target/y;b=np.rint(np.clip(a.astype(np.float64)*gain,0,255)).astype('uint8')
 after=mean_y(b)
 if abs(after-target)>.001:raise ValueError('Quantized mean outside tolerance')
 return b,dict(original_mean_y=y,dark_mean_y=after,input_gain=gain)

def match_mean(a,target):
 """One RGB gain, uint8 LUT, fixed bisection including clipping/rounding."""
 import numpy as np
 weights=np.array([.299,.587,.114]);levels=np.arange(256,dtype=np.float64);pixels=a.shape[0]*a.shape[1]
 hist=np.stack([np.bincount(a[:,:,c].ravel(),minlength=256) for c in range(3)]).astype(np.float64)
 def evaluate(g):
  lut=np.rint(np.clip(levels*g,0,255)).astype('uint8')
  return float((hist@lut.astype(float))@weights/(pixels*255)),lut
 lo,hi=0.,1.
 while evaluate(hi)[0]<target:
  hi*=2
  if hi>4096:raise ValueError('Cannot reach target mean without inventing image values')
 best=None
 for _ in range(50):
  g=(lo+hi)/2;y,lut=evaluate(g);candidate=(abs(y-target),g,y)
  if best is None or candidate[0]<best[0]:best=candidate
  if y<target:lo=g
  else:hi=g
 _,gain,y=best;_,lut=evaluate(gain)
 if abs(y-target)>.001:raise ValueError('Cannot match target within 0.001 at uint8 precision')
 b=lut[a]
 return b,dict(airnet_output_mean_y=mean_y(a),target_mean_y=target,final_mean_y=y,output_gain=gain,
  final_saturated_high_channel_fraction=float(hist[:,lut==255].sum()/(3*pixels)),mean_error=y-target)
