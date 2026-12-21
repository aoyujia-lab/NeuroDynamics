function test_hznu_vertex()
% Independent full-matrix OLS reference, including the 2048-vertex boundary.
stream=RandStream('mt19937ar','Seed',17);
n=100; m=2052;
data=1000+randn(stream,m+2,n);
W=kron(speye(4),ones(1,m/4)/(m/4));
motion=["trans_x","trans_y","trans_z","rot_x","rot_y","rot_z"];
names=["csf","white_matter","framewise_displacement",motion,motion+"_derivative1"];
A=randn(stream,n,15); A(1,:)=NaN;
T=array2table(A,'VariableNames',names);
[S,base]=hznu_vertex_regression(data,T,W);
Y=data(1:m,2:end)';
for group={1,2,3,4:9,10:15}
    X=[A(2:end,group{1}) ones(n-1,1)];
    Y=Y-X*(X\Y);
end
assert(max(abs(W*Y(10:end,:)'-S.roisignals_noGSR),[],'all')<1e-9);
X=[mean(Y,2) ones(n-1,1)];
Y=Y-X*(X\Y);
assert(max(abs(W*Y(10:end,:)'-S.roisignals_GSR),[],'all')<1e-9);
assert(max(abs(mean(W*data(1:m,11:end),2)-base))<1e-9);
% Common physiological design and fixed ROI baseline commute with averaging.
Q=orth(detrend(randn(stream,n-10,20)));
z=Y(10:end,:);
vertex=(W*(z-Q*(Q'*z))').*(100./base);
roi=S.roisignals_GSR.*(100./base);
assert(max(abs(vertex-(roi-(roi*Q)*Q')),[],'all')<1e-9);
disp('Vertex regression, retained volumes, PSC and ROI equivalence verified.');
end
