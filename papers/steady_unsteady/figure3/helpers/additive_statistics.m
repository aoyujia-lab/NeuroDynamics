function [T,spec] = additive_statistics(S,f,peak,masks,labels,dataset)
% Compare model vs rest, task vs model and task vs rest within participants.
% Family membership is assigned here. Both UESTC tasks enter the same BH step.
dataset=string(dataset);
labels=string(labels);
n=size(S,2);
df=f(2)-f(1);
x=log(f/exp(mean(log(f(~peak)))));
[fit,level,chi]=fit_linear_power_law(reshape(S,numel(f),[]),x,~peak);
fit=reshape(fit,size(S));
fraction=100*S./sum(S,1);
spec=struct('raw',S,'fit',fit,'dev',S-fit,'fraction',fraction,'f',f, ...
    'labels',labels,'masks',masks,'dataset',dataset);

stream=RandStream('mt19937ar','Seed',1);
signs=2*(rand(stream,10000,n)>.5)-1;
draw=randi(stream,n,n,10000);
effect_draw=randi(RandStream('mt19937ar','Seed',1),n,n,10000);
T=compare(reshape(level,n,3),"Background","Level");
T=[T;compare(reshape(chi,n,3),"Background","Exponent")];
for k=1:numel(labels)
    band=masks(:,k);
    T=[T;compare(squeeze(sum(S(band,:,:),1))*df,"Absolute",labels(k)); ...
        compare(squeeze(sum(spec.dev(band,:,:),1))*df,"Deviation",labels(k)); ...
        compare(squeeze(sum(fraction(band,:,:),1)),"Fractional",labels(k))];
end

    function rows=compare(y,scale,metric)
        family=scale;
        if scale=="Deviation", family="Background"; end
        if dataset=="HZNU", family="HZNU_"+family; else, family="UESTC_"+family; end
        pairs=[2 1;3 2;3 1];
        names=["Model - Rest","Task - Model","Task - Rest"];
        rows=table();
        for j=1:3
            v=y(:,pairs(j,1))-y(:,pairs(j,2));
            ci=prctile(mean(v(draw),1),[2.5 97.5]);
            p=(1+nnz(abs(signs*v/n)>=abs(mean(v))-1e-15))/10001;
            z=v(effect_draw);
            dz_ci=prctile(mean(z,1)./std(z,0,1),[2.5 97.5]);
            rows=[rows;table(dataset,scale,metric,family,names(j),n,mean(v),ci(1),ci(2), ...
                p,mean(v)/std(v),dz_ci(1),dz_ci(2),nnz(v<0),'VariableNames', ...
                {'Dataset','Scale','Metric','Family','Pair','N','Difference','CI_low','CI_high', ...
                 'P','Cohen_dz','dz_low','dz_high','N_below'})];
        end
    end
end
