function F = frequency_ple_clusters(F, values, options)
% Paired sign-flip test with maximum cluster mass.
% Share each participant sign across frequencies, contrasts and spectral measures.
% Compute permuted t statistics from the signed sums and fixed sums of squares.
fields = {'raw', 'ple_removed'};
fields = fields(1:numel(values));
nSub = size(values{1}, 2);
nPair = size(F.raw.pairs, 1);
stream = RandStream('mt19937ar', 'Seed', options.seed);
signs = 2*double(rand(stream, nSub, options.n_perm) > .5)-1;
df = nSub-1;
tcrit = sqrt(df*(1/betaincinv(options.forming_alpha,df/2,.5)-1));
null = zeros(options.n_perm, numel(fields)*nPair);

for scale = 1:numel(fields)
    S = F.(fields{scale});
    S.cluster_t = zeros(size(S.estimate));
    for ip = 1:nPair
        a = S.pairs(ip, 1);
        b = S.pairs(ip, 2);
        D = values{scale}(:, :, b) - values{scale}(:, :, a);
        sum_squares = sum(D.^2, 2);
        observed_sum = sum(D, 2);
        observed_t = observed_sum*sqrt(nSub-1) ./ ...
            sqrt(max(nSub*sum_squares-observed_sum.^2, 0));
        observed_t(sum_squares == 0) = 0;
        S.cluster_t(:, ip) = observed_t;
        S.clusters{ip} = [find_clusters(observed_t, tcrit, 'pos'); ...
            find_clusters(observed_t, tcrit, 'neg')];

        permuted_sum = D*signs;
        permuted_t = permuted_sum*sqrt(nSub-1) ./ ...
            sqrt(max(nSub*sum_squares-permuted_sum.^2, 0));
        permuted_t(sum_squares == 0, :) = 0;
        null(:, (scale-1)*nPair+ip) = maximum_cluster_mass(permuted_t, tcrit)';
    end
    F.(fields{scale}) = S;
end

% One maximum per permutation covers both signs, all contrasts and both spectra.
joint_null = max(null, [], 2);
for scale = 1:numel(fields)
    S = F.(fields{scale});
    S.cluster_mask = false(size(S.estimate));
    S.cluster_p = ones(size(S.estimate));
    for ip = 1:nPair
        groups = S.clusters{ip};
        for k = 1:numel(groups)
            groups(k).p_cluster = (1+nnz(joint_null >= groups(k).mass))/(options.n_perm+1);
            S.cluster_p(groups(k).idx, ip) = groups(k).p_cluster;
            if groups(k).p_cluster < options.cluster_alpha
                S.cluster_mask(groups(k).idx, ip) = true;
            end
        end
        S.clusters{ip} = groups;
    end
    F.(fields{scale}) = S;
end
F.cluster_max_mass_null = joint_null;
F.cluster_options = options;
F.cluster_tcrit = tcrit;
end

function groups = find_clusters(t, threshold, direction)
if strcmp(direction, 'pos')
    mask = t > threshold;
else
    mask = t < -threshold;
end
edge = diff([false; mask; false]);
first = find(edge == 1);
last = find(edge == -1)-1;
groups = repmat(struct('start_idx', [], 'end_idx', [], 'idx', [], ...
    'direction', '', 'mass', [], 'p_cluster', []), numel(first), 1);
for k = 1:numel(first)
    groups(k).start_idx = first(k);
    groups(k).end_idx = last(k);
    groups(k).idx = (first(k):last(k))';
    groups(k).direction = direction;
    groups(k).mass = sum(abs(t(groups(k).idx)));
end
end

function largest = maximum_cluster_mass(t, threshold)
positive = zeros(1, size(t, 2));
negative = positive;
largest = positive;
for i = 1:size(t, 1)
    positive = positive+abs(t(i, :));
    positive(t(i, :) <= threshold) = 0;
    negative = negative+abs(t(i, :));
    negative(t(i, :) >= -threshold) = 0;
    largest = max(largest, max(positive, negative));
end
end
