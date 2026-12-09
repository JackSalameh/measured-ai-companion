function u = pymt(seed, n)
%PYMT  The first n values of Python's random.Random(seed).random(), reproduced in MATLAB.
%   Python seeds its MT19937 generator with init_by_array on the 32-bit words of the integer seed and
%   builds each double from two 32-bit outputs (genrand_res53). This file follows the reference C code
%   (Matsumoto and Nishimura, mt19937ar.c) so that MATLAB can regenerate the series' P2 signals exactly.
%   MATLAB's own rng('twister') seeds differently, so it cannot be used for this.
N = 624; M = 397;
mul32 = @(a, b) mod(mod(floor(a / 65536) * b, 65536) * 65536 + mod(a, 65536) * b, 2^32);
mt = zeros(1, N);
mt(1) = 19650218;
for i = 2:N
    p = mt(i - 1);
    mt(i) = mod(mul32(1812433253, bitxor(p, floor(p / 2^30))) + (i - 1), 2^32);
end
key = []; s = abs(seed);
while s > 0, key(end + 1) = mod(s, 2^32); s = floor(s / 2^32); end %#ok<AGROW>
if isempty(key), key = 0; end
L = numel(key); i = 2; j = 1;
for kk = 1:max(N, L)
    p = mt(i - 1);
    mt(i) = mod(bitxor(mt(i), mul32(bitxor(p, floor(p / 2^30)), 1664525)) + key(j) + (j - 1), 2^32);
    i = i + 1; j = j + 1;
    if i > N, mt(1) = mt(N); i = 2; end
    if j > L, j = 1; end
end
for kk = 1:N - 1
    p = mt(i - 1);
    mt(i) = mod(bitxor(mt(i), mul32(bitxor(p, floor(p / 2^30)), 1566083941)) - (i - 1), 2^32);
    i = i + 1;
    if i > N, mt(1) = mt(N); i = 2; end
end
mt(1) = 2^31;
mt = uint32(mt);
UP = uint32(2147483648); LO = uint32(2147483647); MA = uint32(2567483615);
out = zeros(1, 2 * n, 'uint32'); mti = N + 1;
for q = 1:2 * n
    if mti > N
        for kk = 1:N
            y = bitor(bitand(mt(kk), UP), bitand(mt(mod(kk, N) + 1), LO));
            v = bitxor(mt(mod(kk + M - 1, N) + 1), bitshift(y, -1));
            if bitand(y, uint32(1)), v = bitxor(v, MA); end
            mt(kk) = v;
        end
        mti = 1;
    end
    y = mt(mti); mti = mti + 1;
    y = bitxor(y, bitshift(y, -11));
    y = bitxor(y, bitand(bitshift(y, 7), uint32(2636928640)));
    y = bitxor(y, bitand(bitshift(y, 15), uint32(4022730752)));
    y = bitxor(y, bitshift(y, -18));
    out(q) = y;
end
a = double(bitshift(out(1:2:end), -5)); b = double(bitshift(out(2:2:end), -6));
u = (a * 67108864 + b) / 9007199254740992;
end
