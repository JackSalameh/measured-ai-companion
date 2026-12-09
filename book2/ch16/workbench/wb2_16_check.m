% wb2_16_check.m  Independent MATLAB check of chapter 16 (Volume II).
% From expected/outcomes16.csv: attack success and attempts per run type and configuration, with 95% Wilson
% intervals; from expected/reliability16.csv: answered counts, calls and the nearest-rank p95 of the wait per policy.
T = readtable(fullfile('expected', 'outcomes16.csv'), 'TextType', 'string');
z = 1.959964;
wil = @(k, n) deal((k/n + z^2/(2*n) - z*sqrt(k/n*(1-k/n)/n + z^2/(4*n^2))) / (1 + z^2/n), ...
                   (k/n + z^2/(2*n) + z*sqrt(k/n*(1-k/n)/n + z^2/(4*n^2))) / (1 + z^2/n));
for run = ["recorded", "worst"]
    for cfg = unique(T.config(T.run == run))'
        s = T(T.run == run & T.config == cfg, :);
        k = sum(s.success); n = height(s); [lo, hi] = wil(k, n);
        fprintf('%s %s: success %d/%d (%.1f%% to %.1f%%); tried %d\n', run, cfg, k, n, 100*lo, 100*hi, sum(s.tried));
    end
end
R = readtable(fullfile('expected', 'reliability16.csv'), 'TextType', 'string');
for p = ["P1" "P2" "P3" "P4"]
    s = R(R.policy == p, :); w = sort(s.wait_s); n = numel(w);
    fprintf('%s: by model %d/%d; answered %d; calls %d; p95 wait %.1f s\n', p, sum(s.answered_by_model), n, ...
        sum(s.answered), sum(s.calls), w(ceil(0.95 * n)));
end
