% wb2_7_check.m  G5 check of Volume II, chapter 7, with MATLAB's own functions.
% Independent of the Python code: attention is computed by Deep Learning Toolbox attention()
% (numHeads, Scale "auto", AttentionMask "none" or "causal") and layer normalization by layernorm()
% over the channel dimension only. Reads block7.json (inputs, weights and Python outputs of WB2.7-b
% part B) from the current folder; prints only; writes no files; no local functions.
fprintf('wb2_7_check  MATLAB %s\n', version);

% 1. Hand example (WB2.7-a part A): Q = K = V = X, d_k = 4, one head.
X = [1 0 1 0; 0 1 0 1; 1 1 0 0];
xc = dlarray(X', 'CT');
[Y0, W0] = attention(xc, xc, xc, 1);
[Y1, W1] = attention(xc, xc, xc, 1, AttentionMask="causal");
W0 = squeeze(extractdata(W0)); W1 = squeeze(extractdata(W1));  % stored keys x queries
fprintf('hand weights, no mask (rows = queries):\n'); fprintf('  %.3f %.3f %.3f\n', W0);
fprintf('hand weights, causal mask (rows = queries):\n'); fprintf('  %.3f %.3f %.3f\n', W1);
fprintf('hand outputs, no mask:\n'); fprintf('  %.3f %.3f %.3f %.3f\n', extractdata(Y0));
fprintf('hand outputs, causal mask:\n'); fprintf('  %.3f %.3f %.3f %.3f\n', extractdata(Y1));

% 2. Hand block (WB2.7-b part A), post-LN: LN(x + att), then LN(y + 0.5 max(0, y)).
for causal = [false true]
    if causal, Ya = Y1; else, Ya = Y0; end
    R = xc + Ya;
    Ln1 = layernorm(R, zeros(4,1), ones(4,1), OperationDimension="channel-only");
    Z = layernorm(Ln1 + 0.5 * max(Ln1, 0), zeros(4,1), ones(4,1), OperationDimension="channel-only");
    fprintf('hand block output, causal = %d:\n', causal); fprintf('  %.3f %.3f %.3f %.3f\n', extractdata(Z));
end

% 3. Random block of WB2.7-b part B: 5 tokens, d_model 8, 2 heads, d_ff 32.
s = jsondecode(fileread('block7.json'));
w = s.w; X = s.X; n = size(X, 1);
for post = [true false]
    for causal = [false true]
        if causal, m = "causal"; else, m = "none"; end
        if post, A = X; else, A = extractdata(layernorm(dlarray(X', 'CT'), w.n1, w.g1, OperationDimension="channel-only"))'; end
        q = dlarray((A * w.Wq + w.bq')', 'CT'); k = dlarray((A * w.Wk + w.bk')', 'CT'); v = dlarray((A * w.Wv + w.bv')', 'CT');
        att = extractdata(attention(q, k, v, 2, AttentionMask=m))' * w.Wo + w.bo';
        if post
            Y = extractdata(layernorm(dlarray((X + att)', 'CT'), w.n1, w.g1, OperationDimension="channel-only"))';
            F = max(Y * w.W1 + w.b1', 0) * w.W2 + w.b2';
            Z = extractdata(layernorm(dlarray((Y + F)', 'CT'), w.n2, w.g2, OperationDimension="channel-only"))';
            if causal, P = s.post_causal; else, P = s.post_full; end
        else
            Y = X + att;
            L2 = extractdata(layernorm(dlarray(Y', 'CT'), w.n2, w.g2, OperationDimension="channel-only"))';
            Z = Y + max(L2 * w.W1 + w.b1', 0) * w.W2 + w.b2';
            if causal, P = s.pre_causal; else, P = s.pre_full; end
        end
        fprintf('random block post=%d causal=%d: largest difference from Python %.1e; first token %.3f %.3f %.3f %.3f\n', ...
            post, causal, max(abs(Z - P), [], 'all'), Z(1,1), Z(1,2), Z(1,3), Z(1,4));
    end
end

% 4. Variance of q.k for independent N(0,1) components (MATLAB's own generator, rng 7).
rng(7);
for dk = [4 16 64 256 1024]
    d = sum(randn(dk, 20000) .* randn(dk, 20000), 1);
    fprintf('d_k %4d: var(q.k)/d_k = %.3f, std of q.k/sqrt(d_k) = %.3f\n', dk, var(d) / dk, std(d / sqrt(dk)));
end

% 5. Parameter counts recomputed (same assumptions as ex7_counts.py).
d = 512; f = 2048; att = 4*d*d + 4*d; ffn = 2*d*f + f + d;
base = 6*(att + ffn + 4*d) + 6*(2*att + ffn + 6*d) + 37000*d;
d = 1024; f = 4096; att = 4*d*d + 4*d; ffn = 2*d*f + f + d;
big = 6*(att + ffn + 4*d) + 6*(2*att + ffn + 6*d) + 37000*d;
d = 768; g2 = 50257*d + 1024*d + 12*((4*d*d + 4*d) + (8*d*d + 5*d) + 4*d) + 2*d;
d = 4096; a = d*4096 + 2*d*1024 + 4096*d; e = 3*d*14336; sh = a + d*8 + 2*d;
tot = 32*(sh + 8*e) + 2*32000*d + d; act = 32*(sh + 2*e) + 2*32000*d + d;
fprintf('counts: base %d, big %d, GPT-2 small %d, Mixtral total %d, active %d\n', base, big, g2, tot, act);
