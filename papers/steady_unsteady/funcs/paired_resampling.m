function S = paired_resampling(difference, nPerm, seed)
% Independent participants in columns; paired differences/outcomes in rows.
% Bootstrap estimates uncertainty; two-sided sign flips test a zero effect.
if nargin<2, nPerm=10000; end
if nargin<3, seed=1; end
n=size(difference,2);
[S.estimate,lo,hi]=bootstrap_mean(difference,10000,seed);
S.ci=[lo hi];
S.se=std(difference,0,2)/sqrt(n);
S.t=S.estimate./S.se;
S.t(S.se==0 & S.estimate==0)=0;
S.dz=mean(difference,2)./std(difference,0,2);
stream=RandStream('mt19937ar','Seed',seed+1);
signs=2*double(rand(stream,n,nPerm)>.5)-1;
S.p_perm=zeros(size(S.estimate));
for first=1:128:size(difference,1)
    rows=first:min(first+127,size(difference,1));
    d=difference(rows,:);
    % With fixed sum(d.^2), |paired t| is monotonic in |sum(d)|.
    observed=abs(sum(d,2));
    tolerance=1e-12*max(1,observed);
    S.p_perm(rows)=(1+sum(abs(d*signs)>=observed-tolerance,2))/(nPerm+1);
end
S.n=n;
S.n_bootstrap=10000;
S.n_permutations=nPerm;
S.seed=seed;
S.method='Participant bootstrap percentile CI; two-sided paired-t sign-flip test';
end
