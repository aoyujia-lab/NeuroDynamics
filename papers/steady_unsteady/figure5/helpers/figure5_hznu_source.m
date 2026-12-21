function figure5_hznu_source(I,out)
% Export the HZNU source tables associated with Figure 5.
if ~isfolder(out), mkdir(out); end
[r,q]=find(~eye(6));
ix=sub2ind([6 6],r,q);
T=table(r,q,I.psd.accuracy(ix),I.glm.accuracy(ix),'VariableNames',{'Reference','Query','PSD','GLM'});
assert(max(abs(mean(T{:,3:4})-I.mean_accuracy))<1e-10);
writetable(T,fullfile(out,'F5_run_pairs.csv'));
% All participants have all 30 ordered pairs, so the jackknife
% pseudovalue is the participant's mean across ordered pairs.
n=numel(I.subjects);
A=reshape(I.psd.correct,n,[]);
B=reshape(I.glm.correct,n,[]);
a=mean(A(:,ix),2); b=mean(B(:,ix),2);
assert(n==20 && all(isfinite(a+b)));
[W,signs]=figure5_resample_design(n,10000);
d=b-a;
p=(1+nnz(abs(signs*d)>=abs(sum(d))-1e-12))/10001;
Y=[a b d];
bounds=linear_ci(W*Y/n);
summary=table(["PSD";"GLM";"GLM_minus_PSD"],mean(Y)',bounds(1,:)',bounds(2,:)',[NaN;NaN;p], ...
    'VariableNames',{'Measure','Estimate','Low95','High95','PairedSignFlipP'});
disp(summary);
writetable(summary,fullfile(out,'F5_estimates.csv'));
writetable(array2table(Y,'VariableNames',{'PSD','GLM','Difference'}),fullfile(out,'F5_participants.csv'));
end
