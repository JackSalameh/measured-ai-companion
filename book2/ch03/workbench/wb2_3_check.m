%WB2_3_CHECK  Chapter 3 (Volume II) on the MATLAB side: the same CWRU files, MATLAB's own functions.
%   1. Defect frequencies from bearingFaultBands (Predictive Maintenance Toolbox) for the drive-end bearing.
%   2. For every fault record: the band of largest kurtosis among five candidate bands, the envelope
%      spectrum (butter/zp2sos/filtfilt, hilbert, periodic hann, fft) and its largest peak in 10-400 Hz.
%   3. The 13 features of the first two segments of records 105, 130, 222 and 97.
%   Prints lines that test_wb2_3.py compares with expected/g5_python.txt.
%   Set CWRU to the folder holding the downloaded .mat files.
CWRU = getenv('MEASUREDAI_CWRU'); if isempty(CWRU), CWRU = 'D:\Documents\Amazon KDP\Book2\data\cwru'; end
FS = 12000; SEG = 2048;
MULT = struct('IR', 5.4152, 'OR', 3.5848, 'B', 4.7135);
fb = bearingFaultBands(1797/60, 9, 0.3126, 1.537, 0, 'Domain', 'frequency');
fprintf('bands %s\n', strjoin(compose('%.4f', mean(fb, 2)'), ' '));
first = struct('IR', [105 169 209 3001], 'B', [118 185 222 3005], 'OR', [130 197 234]);
locs = {'IR', 'B', 'OR'};
for c = 1:3
    for f0 = first.(locs{c})
        for ld = 0:3
            f = f0 + ld; [x, fr] = loadcwru(CWRU, f, ld); %#ok<ASGLU>
            [fe, env, band] = envspec(x, FS);
            sel = fe > 10 & fe < 400; fs_ = fe(sel); [~, i] = max(env(sel));
            fprintf('peak %d %d %.6f\n', f, band(1), fs_(i));
        end
    end
end
for f = [105 130 222 97]
    ld = 0; [x, fr] = loadcwru(CWRU, f, ld);
    for s = 0:1
        seg = x(s * SEG + (1:SEG));
        fprintf('feat %d %d %s\n', f, s, strjoin(compose('%.10g', feats(seg, fr, FS, MULT)), ' '));
    end
end

function [x, fr] = loadcwru(folder, f, ld)
TABLE = [1797 1772 1750 1730];
m = load(fullfile(folder, sprintf('%d.mat', f)));
k = fieldnames(m); de = k(endsWith(k, '_DE_time'));
own = de(startsWith(de, sprintf('X%03d_', f)));
if ~isempty(own), x = m.(own{1}); else, x = m.(de{1}); end
x = double(x(:));
r = k(endsWith(k, 'RPM'));
if ~isempty(r), fr = double(m.(r{1})(1)) / 60; else, fr = TABLE(ld + 1) / 60; end
if f >= 97 && f <= 100                       % normal baseline: 48 kHz, reduce to 12 kHz as SciPy does
    [b, a] = cheby1(8, 0.05, 0.8 / 4);
    y = filtfilt(b, a, x); x = y(1:4:end);
end
end

function k = kurt(y)
y = y - mean(y); k = mean(y .^ 4) / mean(y .^ 2) ^ 2;
end

function [fe, a, band] = envspec(x, fs)
B = [500 1500; 1500 2500; 2500 3500; 3500 4500; 4500 5500];
best = -inf;
for j = 1:5
    [z, p, k] = butter(4, B(j, :) / (fs / 2), 'bandpass'); [sos, g] = zp2sos(z, p, k);
    y = filtfilt(sos, g, x); kk = kurt(y);
    if kk > best, best = kk; band = B(j, :); yb = y; end
end
e = abs(hilbert(yb)); e = e - mean(e); n = numel(e);
w = hann(n, 'periodic'); A = fft(e .* w);
a = 2 * abs(A(1:floor(n / 2) + 1)) / sum(w); fe = (0:floor(n / 2))' * fs / n;
end

function v = feats(seg, fr, fs, MULT)
x = seg - mean(seg); n = numel(x); rms = sqrt(mean(x .^ 2));
v = [rms, mean(x .^ 4) / rms ^ 4, max(abs(x)) / rms, mean(x .^ 3) / rms ^ 3];
[f, a] = envspec(seg, fs); ref = median(a(f > 10 & f < 500));
for key = {'IR', 'OR', 'B'}
    k = round(MULT.(key{1}) * fr * n / fs);
    v(end + 1) = max(a(k:k + 2)) / ref; %#ok<AGROW>
end
w = hann(n, 'periodic'); X = abs(fft(x .* w)) .^ 2; X = X(1:n / 2 + 1); fq = (0:n / 2)' * fs / n; tot = sum(X);
for lo = 0:1000:5000
    v(end + 1) = sum(X(fq >= lo & fq < lo + 1000)) / tot; %#ok<AGROW>
end
end
