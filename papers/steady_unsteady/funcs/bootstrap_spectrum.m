function [average,low,high] = bootstrap_spectrum(data)
% Input: frequency x participant x condition. Pointwise percentile intervals.
nf=size(data,1); nc=size(data,3); n=size(data,2);
values=reshape(permute(data,[1 3 2]),nf*nc,n);
[average,low,high]=bootstrap_mean(values,10000,1);
average=reshape(average,nf,nc);
low=reshape(low,nf,nc); high=reshape(high,nf,nc);
end
