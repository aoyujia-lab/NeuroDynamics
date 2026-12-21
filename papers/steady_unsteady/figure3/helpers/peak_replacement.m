function [scan,summary,contrasts] = peak_replacement(rest,steady,peak,lf,df)
% Replace the six peak bins in absolute PSD, then normalize each participant.
n=size(rest,2);
S=cat(3,rest',rest',steady');
B=10000;
S(:,peak,2)=S(:,peak,3);
assert(isequal(S(:,~peak,1),S(:,~peak,2)) && isequal(S(:,peak,2),S(:,peak,3)));
total=squeeze(sum(S,2))*df;
F=S./sum(S,2); % Fraction per discrete bin; sum over retained bins equals 1.
assert(max(abs(sum(F,2)-1),[],'all')<1e-12);
L=squeeze(sum(S(:,lf,:),2))*df; Q=squeeze(sum(F(:,lf,:),2));
assert(isequal(L(:,1),L(:,2)) && max(abs(L./total-Q),[],'all')<1e-12);
% Match the participant draws used for the three spectral contrasts.
stream=RandStream('mt19937ar','Seed',1);
w=2*(rand(stream,B,n)>.5)-1;
idx=randi(stream,n,n,B)';
pairs=[2 1;3 2;3 1];
labels=["Model - Rest";"Task - Model";"Task - Rest"];
d=100*(Q(:,pairs(:,1))-Q(:,pairs(:,2)));
ci=zeros(2,3);
pval=zeros(3,1);
for k=1:3
    v=d(:,k);
    ci(:,k)=bounds95(mean(v(idx),2));
    pval(k)=(1+nnz(abs(w*v/n)>=abs(mean(v))-1e-15))/(B+1);
end
contrasts=table(labels,mean(d)',ci(1,:)',ci(2,:)',sum(d<0)',pval,spm_P_FDR(pval), ...
    'VariableNames',{'Pair','Difference_pp','CI_low','CI_high','N_lower','P','BHq'});

% Average participant fractions. Solve the group crossing, not the mean of individual roots.
b=0:.05:.50;
share=@(x) (1-x).*L(:,2)./(total(:,2)-L(:,2).*x);
sim=share(b); assert(max(abs(sim(:,1)-Q(:,2)))<1e-12);
assert(all(diff(sim,1,2)<0,'all'));
root=solve_group(L(:,2),total(:,2),Q(:,3));
boot=solve_group(L(idx+n),total(idx+n),Q(idx+2*n));
rootCI=bounds95(boot(:));
delta=100*(sim-Q(:,1)); obs=100*mean(Q(:,3)-Q(:,1));
scanCI=zeros(2,numel(b));
for k=1:numel(b)
    v=delta(:,k); scanCI(:,k)=bounds95(mean(v(idx),2));
end
scan=table(100*b',100*mean(sim)',mean(delta)',scanCI(1,:)',scanCI(2,:)',...
    'VariableNames',{'Imposed_pct','LF_share_pct','Change_pp','CI_low_pp','CI_high_pp'});
summary=table(obs,100*root,100*rootCI(1),100*rootCI(2), ...
    'VariableNames',{'Observed_change_pp','Reduction_pct','CI_low','CI_high'});
end

function r=solve_group(l,t,target)
% Allow signed solutions in bootstrap resamples to avoid clipping at zero.
if iscolumn(l), l=l'; t=t'; target=target'; end
lo=-ones(size(l,1),1); hi=-lo;
for k=1:42
    mid=(lo+hi)/2; above=mean((1-mid).*l./(t-mid.*l)-target,2)>0;
    lo(above)=mid(above); hi(~above)=mid(~above);
end
r=(lo+hi)/2;
assert(max(abs(mean((1-r).*l./(t-r.*l)-target,2)))<1e-9);
end
function ci=bounds95(x)
x=sort(x(:)); ci=interp1(((1:numel(x))-.5)/numel(x),x,[.025;.975]);
end
