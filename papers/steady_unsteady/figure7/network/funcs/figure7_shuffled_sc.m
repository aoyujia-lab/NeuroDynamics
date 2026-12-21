function [W, audit] = figure7_shuffled_sc(raw, F, seed)
% Shuffle the upper-triangle weights and iteratively match node strength.
% The dense null preserves degree and matches strength. The weight histogram can change.
rng(F.sc_null_seed + seed, 'twister');
n = size(raw, 1);
upper = find(triu(true(n), 1));
weights = raw(upper);
W = zeros(n);
W(upper) = weights(randperm(numel(weights)));
W = W + W';

strength = sum(raw, 2);
for iteration = 1:F.strength_iterations
    scale = sqrt(strength ./ sum(W, 2));
    W = W .* (scale * scale');
    error_strength = max(abs(sum(W, 2) - strength) ./ strength);
    if error_strength < F.strength_tolerance
        break
    end
end

% Save the matching error before row-normalizing the input weights.
audit.relative_strength_error = error_strength;
audit.degree_error = max(abs(sum(W > 0, 2) - sum(raw > 0, 2)));
audit.iterations = iteration;
audit.seed = F.sc_null_seed + seed;
audit.raw = W;
W = W ./ sum(W, 2);
end
