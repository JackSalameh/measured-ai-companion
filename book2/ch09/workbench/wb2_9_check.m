% wb2_9_check.m  Independent MATLAB check of chapter 9 (Volume II), part 1 of 2.
% Self-contained: no files needed. Run in MATLAB (desktop or MATLAB Online) and send back the output.
% Inputs are copied from the Python programs' inputs (price table of 22 Nov 2026, token counts of
% wb2_9_a_budget.py); MATLAB recomputes every derived number independently.

fprintf('wb2_9_check part 1  MATLAB %s\n', version);

%% 1. Context budget (WB2.9-a): window 2048, answer reserve 300
window = 2048; reserve = 300;
fixed = [272 344 10];                       % instructions, tool definition, current message
left = window - reserve - sum(fixed);
fprintf('budget: fixed %d, left for history and retrieval %d\n', sum(fixed), left);
% truncate: history 1101 tokens, retrieved 0; compact: history 492, retrieved 625 (own ticket excluded from retrieval)
fprintf('unused: truncate %d, compact %d\n', left - 1101 - 0, left - 492 - 625);
fprintf('share of retrieval kept by compact: %d of 40 tickets = %.1f %%\n', 28, 100*28/40);
fprintf('visible numbers in older history: truncate %.1f %%, compact %.1f %%\n', 100*8/12, 100*12/12);
fprintf('older customer turns kept word for word: truncate %d of 36 = %.1f %%, compact 0\n', 20, 100*20/36);

%% 2. Prompt caching (ex9_cache_cost): 1000 requests, 800 other input tokens each
prov  = {'OpenAI','Anthropic','Google','Mistral AI'};
pin   = [2.00 2.00 1.50 0.15];              % USD per million input tokens
pcach = [0.10 0.10 0.15 0.015];             % USD per million cached input tokens
minc  = [1024 512 4096 0];                  % minimum cacheable prefix (0 = none stated)
w     = [1 1.25 1 1];                       % cache-write multiplier (Anthropic 5-minute write)
N = 1000; other = 800;
for prefix = [616 2000]
    fprintf('prefix %d tokens\n', prefix);
    for i = 1:4
        plain = N*(prefix + other)*pin(i)/1e6;
        if prefix >= minc(i)
            cached = (prefix*pin(i)*w(i) + (N-1)*prefix*pcach(i) + N*other*pin(i))/1e6;
        else
            cached = plain;
        end
        r = pcach(i)/pin(i);
        be = 1 + (w(i) - 1)/(1 - r);
        fprintf('  %-10s %6.2f -> %6.2f USD (%4.1f%% less)  r = %.3f  break-even k > %.4f\n', ...
            prov{i}, plain, cached, 100*(1 - cached/plain), r, be);
    end
end

%% 3. Break-even formula checked by direct cost comparison (Anthropic, prefix 616)
% cost of k requests with caching (one write, k-1 reads) vs without, prefix part only
p = 2.00; c = 0.10; ww = 1.25; P = 616;
for k = 1:3
    fprintf('k = %d: without %.6f, with %.6f USD (prefix part)\n', k, k*P*p/1e6, (P*p*ww + (k-1)*P*c)/1e6);
end

%% ===== Part 2 (added 8 Dec 2026, after the recorded runs) =====
fprintf('wb2_9_check part 2\n');
% 4. Exact McNemar tests of WB2.9-b (discordant pairs from the replay)
mc = @(b,c) min(1, 2*binocdf(min(b,c), b+c, 0.5));
fprintf('McNemar reference right 1 vs 15: p = %.3g\n', mc(1,15));
fprintf('McNemar queue right 5 vs 0: p = %.3g\n', mc(5,0));
% 5. Shares out of 60
fprintf('valid first answers, words prompt: %d/60 = %.1f %%; retry fixed %d of %d\n', 39, 100*39/60, 40-39, 21);
% 6. Needle totals from the per-cell counts (rows: 80, 160, 360 tickets; columns: 0..100 %)
C = [2 1 0 1 2; 3 0 0 0 1; 2 0 0 2 2];
fprintf('needle row totals %d %d %d; column totals %d %d %d %d %d; all %d/60\n', sum(C,2), sum(C,1), sum(C(:)));
fprintf('wrong answers: %d (32 + 5 + 7 + 0 = %d)\n', 60 - sum(C(:)), 32+5+7);
% 7. Answers to the problems
left = 8192 - 600 - 5*350 - 150 - 1000;
fprintf('P1 left %d, after history %d, documents %d\n', left, left-2000, floor((left-2000)/180));
fprintf('P2 %.1f %% -> %.1f %%, calls %d (%.1f %% more)\n', 100*41/60, 100*53/60, 79, 100*19/60);
cp = @(x,n) [betainv(0.025, x, n-x+1), betainv(0.975, x+1, n-x)];
a = cp(2,4); b4 = [betainv(0.025,4,1) 1];
fprintf('P4 2/4: %.3f to %.3f; 4/4: %.3f to 1.000\n', a(1), a(2), b4(1));
fprintf('P5 w=2: k > %.3f; w=1.25: k > %.3f (r = 0.1)\n', 1 + 1/0.9, 1 + 0.25/0.9);
