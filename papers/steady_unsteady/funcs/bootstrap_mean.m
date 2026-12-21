function [average, low, high, boot] = bootstrap_mean(values, nBoot, seed)
% Rows are outcomes; columns are independent participants (or paired seeds).
% The same participant draw is used for every row. Percentile 95% intervals.
if nargin<2, nBoot=10000; end
if nargin<3, seed=1; end
n=size(values,2);
stream=RandStream('mt19937ar','Seed',seed);
draw=randi(stream,n,n,nBoot);
weights=full(sparse(draw(:),repelem((1:nBoot)',n),1,n,nBoot))/n;
average=mean(values,2);
low=zeros(size(average)); high=low;
if nargout>3, boot=zeros(size(values,1),nBoot); end
for first=1:128:size(values,1)
    rows=first:min(first+127,size(values,1));
    sampled=values(rows,:)*weights;
    ci=prctile(sampled,[2.5 97.5],2);
    low(rows)=ci(:,1); high(rows)=ci(:,2);
    if nargout>3, boot(rows,:)=sampled; end
end
end
