% wb2_8_check.m  G5 check of Volume II, chapter 8, with MATLAB's own functions.
% Run in the folder that holds the recorded files (run8_*.jsonl, ppl_*.log). Prints only; writes no files;
% no local functions. Independent of the Python code: counts are recomputed from the configuration,
% intervals use tinv, the paired perplexity comparison is rebuilt from the tool's running estimates.
fprintf('wb2_8_check  MATLAB %s\n', version);

% 1. Qwen2.5-0.5B-Instruct from its config.json: 24 layers, d 896, 14 heads, 2 KV heads of 64, d_ff 4864, vocab 151936.
L = 24; d = 896; h = 14; kvh = 2; hd = 64; ff = 4864; V = 151936;
att = 2*d*h*hd + 2*d*kvh*hd + (h*hd + 2*kvh*hd);     % q, o, k, v weights; q, k, v biases
layer = att + 3*d*ff + 2*d;                           % gated feed-forward, two RMS norms
tied = L*layer + V*d + d;
fprintf('qwen params tied %d untied %d\n', tied, tied + V*d);
fprintf('kv 4096 tokens %d bytes\n', 2*L*kvh*hd*2*4096);

% 2. 95%% t-intervals of the latency of the four recorded harness runs.
files = ["run8_q8_0_cache.jsonl", "run8_q8_0_nocache.jsonl", "run8_q4_k_m_cache.jsonl", "run8_q4_k_m_nocache.jsonl"];
for f = files
    lines = strtrim(splitlines(fileread(f))); lines = lines(lines ~= "");
    x = zeros(numel(lines), 1);
    for k = 1:numel(lines), r = jsondecode(lines{k}); x(k) = r.latency_s; end
    n = numel(x); hw = tinv(0.975, n-1) * std(x) / sqrt(n);
    fprintf('interval %s %.4f %.4f %.4f\n', f, mean(x), mean(x) - hw, mean(x) + hw);
end

% 3. Paired perplexity: per-chunk mean log-loss from the running estimates [k]PPL_k (equal tokens per chunk).
nll = cell(1, 2); names = ["ppl_q4_k_m.log", "ppl_q8_0.log"];
for j = 1:2
    tok = regexp(fileread(names(j)), '\[(\d+)\]([\d.]+)', 'tokens');
    P = cellfun(@(c) str2double(c{2}), tok);
    cum = (1:numel(P)) .* log(P);
    nll{j} = [cum(1), diff(cum)];
end
dd = nll{1} - nll{2}; n = numel(dd); hw = tinv(0.975, n-1) * std(dd) / sqrt(n);
fprintf('paired ppl mean %.4f lo %.4f hi %.4f worse %d of %d\n', mean(dd), mean(dd) - hw, mean(dd) + hw, sum(dd > 0), n);

% 4. Block quantization arithmetic: bits per weight for blocks of 32 with a 16-bit scale.
fprintf('bits per weight 8-bit %.2f, 4-bit %.2f\n', 8 + 16/32, 4 + 16/32);
w = single(pi); fprintf('half(pi) = %.6f\n', double(half(w)));
