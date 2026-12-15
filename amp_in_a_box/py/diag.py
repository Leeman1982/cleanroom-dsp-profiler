"""Where is the residual? error energy per octave band and per input-level bin."""
import sys, numpy as np
d = np.load(sys.argv[1]); yp = np.load(sys.argv[2])
x, t = d["xte"], d["yte"]
n = min(len(yp), len(t)); x, t, yp = x[:n], t[:n], yp[:n]
e = yp - t
print("overall ESR dB %.2f" % (10*np.log10(np.sum(e**2)/np.sum(t**2))))
# band split via FFT
def band_energy(sig, lo, hi):
    S = np.fft.rfft(sig); f = np.fft.rfftfreq(len(sig), 1/48000)
    m = (f >= lo) & (f < hi); return np.sum(np.abs(S[m])**2)
bands = [(20,100),(100,200),(200,400),(400,800),(800,1600),(1600,3200),(3200,6400),(6400,12000),(12000,24000)]
print("band        ref_dB   err_dB  band-ESR dB   share of total error")
tot_e = np.sum(np.abs(np.fft.rfft(e))**2)
for lo,hi in bands:
    r = band_energy(t, lo, hi); er = band_energy(e, lo, hi)
    print("%5d-%5d  %6.1f  %6.1f  %7.1f   %5.1f%%" % (lo,hi,10*np.log10(r/len(t)),10*np.log10(er/len(t)),10*np.log10(er/r), 100*er/tot_e))
# level bins: windowed input peak
W = 4800
nw = n // W
xp = np.array([np.max(np.abs(x[i*W:(i+1)*W])) for i in range(nw)])
xdb = 20*np.log10(xp + 1e-9)
print("\ninput-peak bin (dBFS)   frames  ESR dB   err share")
edges = [-100,-45,-35,-28,-22,-16,-10,0,10]
etot = np.sum(e**2)
for lo,hi in zip(edges[:-1], edges[1:]):
    idx = np.where((xdb>=lo)&(xdb<hi))[0]
    if len(idx)==0: continue
    num = sum(np.sum(e[i*W:(i+1)*W]**2) for i in idx); den = sum(np.sum(t[i*W:(i+1)*W]**2) for i in idx)
    print("%5d..%4d   %6d  %7.1f   %5.1f%%" % (lo,hi,len(idx),10*np.log10(num/den+1e-12),100*num/etot))
