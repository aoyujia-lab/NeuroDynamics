function record = figure5_rt_nested_fold(X,y,leftout,F,loss)
% Outer LOSO; select alpha and relative lambda by repeated inner CV.
train=true(numel(y),1); train(leftout)=false;
Xtr=X(train,:); ytr=y(train);
alphas=F.ml.enet_alpha_grid; ratios=F.ml.enet_lambda_ratios;
if nargin<5 || isempty(loss)
    loss=inner_cv_loss(Xtr,ytr,leftout,F);
end
assert(isequal(size(loss),[numel(alphas),numel(ratios)]) && all(isfinite(loss),'all'), ...
    'Invalid inner CV loss grid.');
[~,ind]=min(loss,[],'all','linear');
[ia,il]=ind2sub(size(loss),ind);
[x,xt]=scale(Xtr,X(leftout,:));
largest=max(abs(x'*(ytr-mean(ytr))))/numel(ytr);
assert(largest>0,'No variation in outer training associations.');
% lasso solves in descending order and returns coefficients in ascending order.
lambdas=largest/alphas(ia)*ratios(il:end);
[b,fit]=lasso(x,ytr,'Alpha',alphas(ia),'Lambda',lambdas, ...
    'Standardize',false,'Intercept',true,'RelTol',F.rt_refit_reltol);
assert(fit.Lambda(1)==lambdas(1),'Outer refit did not return the selected lambda first.');
record=struct('fold',leftout,'observed',y(leftout),'predicted',xt*b(:,1)+fit.Intercept(1), ...
    'alpha',alphas(ia),'lambda',lambdas(1),'lambda_ratio',ratios(il), ...
    'inner_sse',loss(ia,il),'inner_loss',loss,'lambda_path_ratios',ratios);
end

function loss=inner_cv_loss(Xtr,ytr,leftout,F)
alphas=F.ml.enet_alpha_grid; ratios=F.ml.enet_lambda_ratios;
loss=zeros(numel(alphas),numel(ratios));
for rep=1:F.ml.enet_repeat
    rng(F.ml.enet_seed+1000*leftout+rep,'twister');
    cv=cvpartition(numel(ytr),'KFold',F.ml.enet_kfold);
    for fold=1:F.ml.enet_kfold
        tr=training(cv,fold); va=test(cv,fold);
        [x,xv]=scale(Xtr(tr,:),Xtr(va,:));
        yy=ytr(tr);
        largest=max(abs(x'*(yy-mean(yy))))/numel(yy);
        assert(largest>0,'No variation in training associations.');
        for ia=1:numel(alphas)
            lambdas=largest/alphas(ia)*ratios;
            [b,fit]=lasso(x,yy,'Alpha',alphas(ia),'Lambda',lambdas, ...
                'Standardize',false,'Intercept',true);
            assert(numel(fit.Lambda)==numel(lambdas) && ...
                max(abs(fit.Lambda(:)-lambdas(:)))<1e-10*max(1,max(lambdas)), ...
                'lasso returned an unexpected lambda order.');
            loss(ia,:)=loss(ia,:)+sum((ytr(va)-(xv*b+fit.Intercept)).^2,1);
        end
    end
end
end

function [train,test]=scale(train,test)
mu=mean(train,1); sd=std(train,0,1); sd(sd==0 | isnan(sd))=1;
train=(train-mu)./sd; test=(test-mu)./sd;
end
