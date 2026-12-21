function report_increment(y,pred,labels,alpha,lambda,ratio,out)
% All comparisons are paired within participant. Predictions are held fixed.
n=numel(y); B=10000; k=size(pred,2);
err=(y-pred).^2; q2=1-sum(err,1)/sum((y-mean(y)).^2); mse=mean(err,1);
draw=randi(RandStream('mt19937ar','Seed',1),n,n,B);
w=full(sparse(draw(:),repelem((1:B)',n),1,n,B))/n;
bM=w'*err;
bQ=1-bM*n./sum((y(draw)-mean(y(draw),1)).^2,1)';
ci=@(x) prctile(x,[2.5 97.5],1)';
cq=ci(bQ); cm=ci(bM); dq=q2(2:end)-q2(1);
cdq=ci(bQ(:,2:end)-bQ(:,1));
d=err(:,2:end)-err(:,1);
draw2=randi(RandStream('mt19937ar','Seed',20261206),n,n,B);
w2=full(sparse(draw2(:),repelem((1:B)',n),1,n,B))/n;
cdm=ci(w2'*d);
s=2*double(rand(RandStream('mt19937ar','Seed',20261207),n,B)>.5)-1;
observed=abs(sum(d,1));
p=(1+sum(abs(s'*d)>=observed-1e-12*max(1,observed),1))'/(B+1);
[ps,idx]=sort(p); m=numel(p);
q=nan(size(p));q(idx)=min(1,cummin(ps.*m./(1:m)','reverse'));
names=["Confounds only";"Confounds + "+labels(2:end)];
T=table(names,repmat(n,k,1),q2',cq(:,1),cq(:,2),mse',cm(:,1),cm(:,2),...
    median(alpha,1)',sum(abs(ratio-1e-4)<1e-12,1)',sum(abs(ratio-1)<1e-12,1)',...
    'VariableNames',{'Model','N','Q2','Q2_low','Q2_high','MSE_ms2','MSE_low','MSE_high',...
    'Median_alpha','Lambda_ratio_min_count','Lambda_ratio_max_count'});
C=table(labels(2:end),dq',cdq(:,1),cdq(:,2),mean(d,1)',cdm(:,1),cdm(:,2),p,q,...
    'VariableNames',{'Added_features','Delta_Q2','Delta_Q2_low','Delta_Q2_high',...
    'Delta_MSE_ms2','Delta_MSE_low','Delta_MSE_high','P_signflip','q_BH'});
[participant,model]=ndgrid(1:n,1:k);
A=table(participant(:),names(model(:)),y(participant(:)),pred(:),err(:),alpha(:),lambda(:),ratio(:),...
    'VariableNames',{'Participant_index','Model','Observed_RT_ms','Predicted_RT_ms','Squared_Error_ms2',...
    'Alpha','Lambda','Lambda_ratio'});
writetable(T,fullfile(out,'model_performance.tsv'),'FileType','text','Delimiter','\t')
writetable(C,fullfile(out,'incremental_performance.tsv'),'FileType','text','Delimiter','\t')
writetable(A,fullfile(out,'held_out_predictions.tsv'),'FileType','text','Delimiter','\t')
disp(C)
end
