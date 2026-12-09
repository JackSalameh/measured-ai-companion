%WB2_2_B_PIPELINE  WB2.2-b on the MATLAB side (Signal Processing Toolbox).
%   Regenerates records R001, R004 and R018 with genrec (same samples as Python), then computes the
%   chapter's band RMS, Welch features, current sidebands, decimation powers, frame depths and
%   envelope lags with MATLAB's own functions: hann, butter, zp2sos, filtfilt, pwelch, decimate,
%   fft and hilbert. Prints name/value pairs that test_wb2_2.py compares with the Python results.
FS = 12000; G = 9.80665; BAND = [2000 4000];
[z, p, k] = butter(4, BAND / (FS / 2), 'bandpass');
[sos, g] = zp2sos(z, p, k);
R = struct();
recs = [0 3 17];
for k = recs
    [v, c] = genrec(k);
    R.(sprintf('r%d_vib_sum', k)) = sum(v);
    R.(sprintf('r%d_vib_ss', k)) = sum(v .^ 2);
    R.(sprintf('r%d_cur_ss', k)) = sum(c .^ 2);
end
for k = [0 3]
    [v, c] = genrec(k);
    y = filtfilt(sos, g, v);
    R.(sprintf('r%d_bandrms', k)) = sqrt(mean(y .^ 2));
    R.(sprintf('r%d_bandrms_mid', k)) = sqrt(mean(y(601:end - 600) .^ 2));
    f = features(v, c, FS, BAND);
    R.(sprintf('r%d_band_ms', k)) = f.band_ms;
    R.(sprintf('r%d_band_frac', k)) = f.band_frac;
    R.(sprintf('r%d_centroid', k)) = f.centroid;
    R.(sprintf('r%d_side_db', k)) = f.side_db;
    R.(sprintf('r%d_naive_power', k)) = bandpower_welch(v(1:5:end), FS / 5, 450, 750, 256);
    R.(sprintf('r%d_dec_power', k)) = bandpower_welch(decimate(v, 5), FS / 5, 450, 750, 256);
end
[v, c] = genrec(17);
a = features(v, c, FS, BAND); b = features(v / G, c, FS, BAND);
R.r17_ratio = a.band_ms / b.band_ms;
% Section B: depth of the frame-by-frame band energy, R004
[v, ~] = genrec(3);
for nseg = [64 128 256 2048]
    w = hann(nseg, 'periodic'); f = (0:nseg / 2) * FS / nseg; sel = f >= BAND(1) & f <= BAND(2);
    st = 1:16:FS - nseg + 1; e = zeros(numel(st), 1);
    for i = 1:numel(st)
        X = fft(v(st(i):st(i) + nseg - 1) .* w); X = X(1:nseg / 2 + 1);
        e(i) = sum(abs(X(sel)) .^ 2);
    end
    R.(sprintf('depth_%d', nseg)) = (max(e) - min(e)) / (max(e) + min(e));
end
% Section E: envelope lag, one pass and zero-phase
t = (0:FS - 1)' / FS; tau = mod(t * 87.5, 1) / 87.5; ref = 2 * exp(-400 * tau);
ys = {g * sosfilt(sos, v), filtfilt(sos, g, v)}; names = {'lag_onepass', 'lag_zerophase'};
for j = 1:2
    env = abs(hilbert(ys{j})); L = -40:40; xc = zeros(size(L));
    for i = 1:numel(L), xc(i) = ref(1001:11000)' * env(1001 + L(i):11000 + L(i)); end
    [~, m] = max(xc); R.(names{j}) = L(m);
end
% Windows: MATLAB's periodic windows against the cosine-sum formulas of WB2.2-a
n = 1024; i = (0:n - 1)'; cw = @(a) sum(((-1) .^ (0:numel(a) - 1)) .* a .* cos(2 * pi * i * (0:numel(a) - 1) / n), 2);
R.win_hann = max(abs(hann(n, 'periodic') - cw([0.5 0.5])));
R.win_hamming = max(abs(hamming(n, 'periodic') - cw([0.54 0.46])));
R.win_blackman = max(abs(blackman(n, 'periodic') - cw([0.42 0.5 0.08])));
R.win_flattop = max(abs(flattopwin(n, 'periodic') - cw([0.21557895 0.41663158 0.277263158 0.083578947 0.006947368])));
R.win_sym_vs_per = max(abs(hann(n) - hann(n, 'periodic')));
fn = fieldnames(R);
for j = 1:numel(fn), fprintf('%s %.15g\n', fn{j}, R.(fn{j})); end

function bp = bandpower_welch(x, fs, lo, hi, nseg)
[p, f] = pwelch(x(:), hann(nseg, 'periodic'), nseg / 2, nseg, fs);
bp = sum(p(f >= lo & f <= hi)) * (f(2) - f(1));
end

function out = features(v, c, FS, BAND)
[p, f] = pwelch(v(:), hann(1024, 'periodic'), 512, 1024, FS);
p = p(2:end); f = f(2:end); sel = f >= BAND(1) & f <= BAND(2); df = f(2) - f(1);
out.band_ms = sum(p(sel)) * df;
out.band_frac = sum(p(sel)) / sum(p);
out.centroid = sum(f .* p) / sum(p);
a = abs(fft(c(:) .* hann(numel(c), 'periodic')));
out.side_db = 20 * log10((a(26) + a(76)) / 2 / a(51));
end
