function S = loso_svm(band_psd)
% Leave all scans of one participant out together. Use every parcel.
% Input order is parcel x participant x condition.
[nROI,nSub,nCond]=size(band_psd);
X=reshape(double(band_psd),nROI,[])';
y=repelem((1:nCond)',nSub);
subject=repmat((1:nSub)',nCond,1);
scores=zeros(numel(y),nCond);
prediction=zeros(size(y));
for i=1:nSub
    test=subject==i;
    model=fitcecoc(X(~test,:),y(~test),'Learners','svm', ...
        'Coding','onevsone','ClassNames',1:nCond);
    [prediction(test),scores(test,:)]=predict(model,X(test,:));
end
auc=zeros(nCond,1);
for c=1:nCond
    [~,~,~,auc(c)]=perfcurve(y==c,scores(:,c),true);
end

S.meta=struct('nROI',nROI,'nSub',nSub,'nCond',nCond,'cvMode','LOSO','pThresh',1);
S.data=struct('X',X,'y',y,'subj_id',subject,'cond_id',y);
S.cv=struct('y_pred',prediction,'scores',scores,'featMask',true(nSub,nROI));
S.metrics=struct('AUC',auc,'macro_AUC',mean(auc),'acc',mean(prediction==y));
end
