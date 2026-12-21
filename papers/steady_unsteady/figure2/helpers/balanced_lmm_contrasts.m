function S = balanced_lmm_contrasts(values,pairs)
% Exact REML variance estimates for complete, balanced random-intercept data.
% Each contrast is the first condition minus the second.
[~,n,m] = size(values);
assert(all(isfinite(values),'all'),'Balanced REML requires complete observations.');
mu = mean(values,2);
residual = values-mu;
means = mean(residual,3);
between = m*sum(means.^2,2);
within = sum((residual-means).^2,[2 3]);
var_between = between/(n-1);
var_within = within/((n-1)*(m-1));
boundary = var_between<var_within;
var_within(boundary) = (between(boundary)+within(boundary))/((n-1)*m);
df = repmat((n-1)*(m-1),size(mu,1),1);
df(boundary) = (n-1)*m;
S.estimate = reshape(mu(:,:,pairs(:,1))-mu(:,:,pairs(:,2)),size(mu,1),size(pairs,1));
S.se = repmat(sqrt(2*var_within/n),1,size(pairs,1));
S.t = S.estimate./S.se;
S.t(S.se==0 & S.estimate==0) = 0;
S.df = repmat(df,1,size(pairs,1));
end
