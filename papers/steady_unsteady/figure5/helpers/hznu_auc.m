function hznu_auc(hz,root,zjuFile)
% Bootstrap participants across both held-out conditions. Use the same
% four-test replication family as the original classification analysis.
M=hz.models{1};
ids=string(hz.subjects(:));
scores=M.cv.scores;
T=table(ids(M.data.subj_id),M.data.y,M.cv.y_pred,scores(:,1),scores(:,2), ...
    'VariableNames',{'subject','observed','predicted','Rest','Task'});
writetable(T,fullfile(root,'predictions.csv'));
[a,infHZ]=summary_auc(scores);
assert(abs(a(1)-M.metrics.macro_AUC)<1e-10 && numel(infHZ)==24);
q=NaN;
if isfile(zjuFile)
    Z=readtable(zjuFile,'FileType','text','Delimiter','\t','TextType','string');
    features=unique(Z.Feature(startsWith(Z.Feature,"ZJU")),'stable');
    assert(numel(features)==2);
    for k=1:2
        B=sortrows(Z(Z.Feature==features(k),:),{'TrueCondition','Subject'});
        if k==1, ids=B.Subject; else, assert(isequal(ids,B.Subject)); end
        [z(k,:),influence(:,k)]=summary_auc([B.Score_Rest B.Score_Task]);
    end
    [~,signs]=figure5_resample_design(size(influence,1),10000);
    p=flip_test(influence(:,1)-influence(:,2),z(1,1)-z(2,1),signs);
    adjusted=spm_P_FDR([a(4);z(:,4);p]);
    q=adjusted(1);
else
    warning('Missing ZJU predictions. Replication family q is unavailable.');
end
writetable(array2table([a q],'VariableNames',{'auc','lo','hi','p','q'}),fullfile(root,'auc.csv'));
end

function [a,v]=summary_auc(s)
n=size(s,1)/2;
K=zeros(n);
for j=1:2
    ix=(j-1)*n+(1:n);
    other=(2-j)*n+(1:n);
    d=s(ix,j)-s(other,j)';
    K=K+.5*((d>0)+.5*(d==0));
end
[W,signs]=figure5_resample_design(n,10000);
ci=linear_ci(sum((W*K).*W,2)/n^2);
estimate=mean(K,'all');
loo=(sum(K,'all')-sum(K,1)'-sum(K,2)+diag(K))/(n-1)^2;
v=n*estimate-(n-1)*loo;
a=[estimate ci' flip_test(v,estimate-.5,signs)];
end

function p=flip_test(v,delta,signs)
x=v-mean(v)+delta;
p=(1+sum(abs(signs*x)>=abs(sum(x))-1e-12))/(size(signs,1)+1);
end
