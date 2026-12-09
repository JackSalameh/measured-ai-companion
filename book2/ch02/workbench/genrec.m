function [vib, cur] = genrec(k)
%GENREC  Record k of the series' P2 motor signals (workbench/data/gen_signals.py, v1.0), in MATLAB.
%   Faulty when mod(k,4) == 3. Uses pymt so the noise matches Python sample for sample.
SEED = 3201; FS = 12000; FR = 25; FSUP = 50; RATE = 87.5; RES = 3000; DECAY = 400;
u = pymt(SEED * 1000 + k, 2 + 4 * FS);
bm = @(u1, u2) sqrt(-2 * log(1 - u1)) .* cos(2 * pi * u2);       % Box-Muller, as Rng.normal
amp = 1 + 0.1 * bm(u(1), u(2));
nv = bm(u(3:4:end), u(4:4:end)); nc = bm(u(5:4:end), u(6:4:end));
t = (0:FS - 1) / FS;
vib = amp * sin(2 * pi * FR * t) + 0.3 * amp * sin(2 * pi * 2 * FR * t) + 0.2 * nv;
cur = 10 * sin(2 * pi * FSUP * t) + 0.05 * nc;
if mod(k, 4) == 3
    tau = mod(t * RATE, 1) / RATE;
    vib = vib + 2 * exp(-DECAY * tau) .* sin(2 * pi * RES * tau);
    cur = cur + 0.3 * (sin(2 * pi * (FSUP - FR) * t) + sin(2 * pi * (FSUP + FR) * t));
end
vib = vib(:); cur = cur(:);
end
