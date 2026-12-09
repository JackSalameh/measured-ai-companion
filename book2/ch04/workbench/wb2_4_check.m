%WB2_4_CHECK  Chapter 4 (Volume II): the NumPy network's loss and gradients against MATLAB's automatic
%   differentiation (Deep Learning Toolbox: dlarray, dlconv, maxpool, fullyconnect, crossentropy,
%   dlgradient). Reads g5_ch4.mat written by g5_export.py; prints the largest relative differences.
S = load('g5_ch4.mat'); p = struct();
x = dlarray(permute(S.x, [3 2 1]), 'SCB');            % 2048 x 1 x 8
y = S.y(:)'; T = zeros(3, numel(y)); T(sub2ind(size(T), y + 1, 1:numel(y))) = 1;
p.W1 = dlarray(permute(S.W1, [3 2 1])); p.b1 = dlarray(S.b1(:));   % K x C x F
p.W2 = dlarray(permute(S.W2, [3 2 1])); p.b2 = dlarray(S.b2(:));
p.W3 = dlarray(S.W3'); p.b3 = dlarray(S.b3(:));                    % F_out x F_in
[loss, gr, z] = dlfeval(@lossfun, p, x, T);
rel = @(a, b) max(abs(a(:) - b(:))) / max(abs(b(:)));
fprintf('loss matlab %.12g python %.12g\n', extractdata(loss), S.loss);
fprintf('logits %.2e\n', rel(extractdata(z)', S.z));
fprintf('gW1 %.2e\ngb1 %.2e\n', rel(permute(extractdata(gr.W1), [3 2 1]), S.gW1), rel(extractdata(gr.b1), S.gb1(:)));
fprintf('gW2 %.2e\ngb2 %.2e\n', rel(permute(extractdata(gr.W2), [3 2 1]), S.gW2), rel(extractdata(gr.b2), S.gb2(:)));
fprintf('gW3 %.2e\ngb3 %.2e\n', rel(extractdata(gr.W3)', S.gW3), rel(extractdata(gr.b3), S.gb3(:)));

function [loss, gr, z] = lossfun(p, x, T)
h = dlconv(x, p.W1, p.b1, 'Stride', 8);
h = relu(h);
h = maxpool(h, 4, 'Stride', 4);
h = dlconv(h, p.W2, p.b2);
h = relu(h);
h = mean(h, 1);                                        % global average over time
h = stripdims(h); h = reshape(h, size(h, 2), size(h, 3));
z = p.W3 * h + p.b3;
loss = crossentropy(softmax(dlarray(z, 'CB')), T);
gr = dlgradient(loss, p);
end
