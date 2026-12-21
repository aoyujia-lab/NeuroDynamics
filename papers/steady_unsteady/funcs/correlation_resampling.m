function S = correlation_resampling(x,y,nPerm,seed)
% Row-wise Pearson r. Shuffle participant correspondence, not signs of r.
% Bootstrap always resamples the paired x/y observations together.
if nargin<3, nPerm=10000; end
if nargin<4, seed=1; end
n=size(x,2); nRows=size(x,1); nBoot=10000;
stream=RandStream('mt19937ar','Seed',seed);
draw=randi(stream,n,n,nBoot);
weights=full(sparse(draw(:),repelem((1:nBoot)',n),1,n,nBoot))/n;
stream=RandStream('mt19937ar','Seed',seed+2);
[~,order]=sort(rand(stream,n,nPerm),1);
S.r=zeros(nRows,1); S.ci=zeros(nRows,2); S.p_perm=zeros(nRows,1);
for row=1:nRows
    a=x(row,:); b=y(row,:);
    ac=a-mean(a); bc=b-mean(b);
    denominator=sqrt(sum(ac.^2)*sum(bc.^2));
    if denominator==0
        S.r(row)=NaN; S.ci(row,:)=NaN; S.p_perm(row)=NaN;
        continue
    end
    S.r(row)=sum(ac.*bc)/denominator;
    am=a*weights; bm=b*weights;
    covariance=(a.*b)*weights-am.*bm;
    variance_a=max(0,a.^2*weights-am.^2);
    variance_b=max(0,b.^2*weights-bm.^2);
    boot=covariance./sqrt(variance_a.*variance_b);
    S.ci(row,:)=prctile(boot,[2.5 97.5]);
    null=ac*reshape(bc(order),n,nPerm)/denominator;
    S.p_perm(row)=(1+sum(abs(null)>=abs(S.r(row))-1e-12))/(nPerm+1);
end
S.n_bootstrap=nBoot; S.n_permutations=nPerm; S.seed=seed;
end
