function [fitted,amplitude,exponent,r2] = fit_linear_power_law(power,log_frequency,fit_mask)
% Fit A*(f/f_ref)^(-exponent) by unweighted least squares in PSD units.
% Amplitude has a closed-form least-squares estimate for each trial exponent.
x = log_frequency(:);
fit_mask = fit_mask(:);
xf = x(fit_mask);
grid = -8:.5:8;
g = exp(-xf*grid);
n = size(power,2);
fitted = nan(size(power));
amplitude = nan(1,n);
exponent = nan(1,n);
r2 = nan(1,n);
for first = 1:256:n
    columns = first:min(first+255,n);
    Y = power(fit_mask,columns);
    valid = isfinite(Y);
    keep = sum(valid,1)>=3;
    Y = Y(:,keep);
    valid = valid(:,keep);
    columns = columns(keep);
    if isempty(columns), continue; end
    Y(~valid) = 0;
    scores = (Y'*g).^2./(double(valid)'*(g.^2));
    [~,best] = max(scores,[],2);
    a = reshape(grid(max(best-1,1)),1,[]);
    b = reshape(grid(min(best+1,numel(grid))),1,[]);
    ratio = (sqrt(5)-1)/2;
    for step = 1:26
        l = b-ratio*(b-a);
        r = a+ratio*(b-a);
        take_right = projection(Y,valid,exp(-xf*r)) > projection(Y,valid,exp(-xf*l));
        a(take_right) = l(take_right);
        b(~take_right) = r(~take_right);
    end
    chi = (a+b)/2;
    basis = exp(-xf*chi);
    amp = sum(Y.*basis,1)./sum(valid.*basis.^2,1);
    yfit = basis.*amp;
    sse = sum(valid.*(Y-yfit).^2,1);
    sst = sum(valid.*(Y-sum(Y,1)./sum(valid,1)).^2,1);
    sst(sst==0) = NaN;
    amplitude(columns) = amp;
    exponent(columns) = chi;
    r2(columns) = 1-sse./sst;
    fitted(:,columns) = amp.*exp(-x*chi);
end
end

function score = projection(Y,valid,basis)
score = sum(Y.*basis,1).^2./sum(valid.*basis.^2,1);
end
