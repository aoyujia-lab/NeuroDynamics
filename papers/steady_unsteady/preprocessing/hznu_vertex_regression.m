function [S,baseline]=hznu_vertex_regression(data,T,W)
% W maps cortical vertices to parcels. CIFTI may also contain subcortex.
nVertex=size(W,2);
n=size(data,2);
assert(height(T)==n && n>10 && size(data,1)>=nVertex);
mot=["trans_x","trans_y","trans_z","rot_x","rot_y","rot_z"];
blocks={T.csf,T.white_matter,T.framewise_displacement,T{:,mot},T{:,mot+"_derivative1"}};
for k=1:numel(blocks)
    X=[blocks{k}(2:end,:),ones(n-1,1)];
    assert(all(isfinite(X),'all'));
    blocks{k}=orth(X);
end
% Use blocks of vertices, preserving the original sequential projections.
Y=zeros(n-1,nVertex);
baseline=zeros(size(W,1),1);
for start=1:2048:nVertex
    ix=start:min(start+2047,nVertex);
    y=double(data(ix,2:end))';
    baseline=baseline+W(:,ix)*mean(y(10:end,:),1)';
    for k=1:numel(blocks)
        Q=blocks{k};
        y=y-Q*(Q'*y);
    end
    Y(:,ix)=y;
end

S.GS_noGSR=mean(Y,2);
S.mean_FD=mean(T.framewise_displacement(2:end),'omitnan');
S.roisignals_noGSR=W*Y(10:end,:)';
Q=orth([S.GS_noGSR,ones(n-1,1)]);
for start=1:2048:nVertex
    ix=start:min(start+2047,nVertex);
    Y(:,ix)=Y(:,ix)-Q*(Q'*Y(:,ix));
end
S.roisignals_GSR=W*Y(10:end,:)';
clear Y
end
