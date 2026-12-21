function [X,traces,qc] = hznu_design(ppg,resp,n)
% EPI begins at 30 s. Original preprocessing retained volumes 11:end.
assert(min(numel(ppg)/100,numel(resp)/25)>=40+n,'Short physiology trace');
t=(0:39+n)'+.5;
a=band(ppg,100,[.5 5]);
b=band(resp,25,[.05 .8]);
[P,f]=pwelch(a,hann(3000,'periodic'),1500,3000,100);
[~,i]=max(P(21:65));
bpm=f(20+i)*60;
k=peaks(a,65*60/bpm,.7*median(abs(a)));
ibi=diff((k-1)/100);
med=movmedian([ibi(5:-1:1);ibi;ibi(end:-1:end-4)],11);
ok=ibi>.375 & ibi<1.5 & abs(ibi./med(6:end-5)-1)<.3;
beats=(k-1)/100;
mid=beats(1:end-1)+ibi/2;
hr=sample(mid(ok),60./ibi(ok),t);
c=2*pi*sample(beats,(0:numel(k)-1)',t);
l=peaks(b,37.5,.3*median(abs(b-median(b))));
trough=accumarray(cumsum(ismember((l(1):l(end)-1)',l)),b(l(1):l(end)-1),[],@min);
rv=(b(l(1:end-1))-trough)*25./diff(l);
rvt=sample((l(1:end-1)+l(2:end)-2)/50,rv,t);
% Nearest sample, resolving half-sample ties to even.
j=2*floor((t*25+1)/2)+1;
[~,~,rank]=unique(b);
counts=cumsum(accumarray(rank,1))-accumarray(rank,1);
grad=gradient(b);
s=pi*counts(rank(j))/numel(b).*sign(grad(j));
u=(0:39)';
crf=.6*u.^2.7.*exp(-u/1.6)-16/sqrt(18*pi)*exp(-(u-12).^2/18);
rrf=.6*u.^2.1.*exp(-u/1.6)-.0023*u.^3.54.*exp(-u/4.25);
phase=[c 2*c 3*c s 2*s 3*s 4*s c+s c-s];
X=zeros(n+40,20);
X(:,1:2:18)=sin(phase);
X(:,2:2:18)=cos(phase);
X(:,19:20)=[filter(crf,1,hr-mean(hr)),filter(rrf,1,rvt-mean(rvt))];
X=X(41:end,:);
v=resample(ppg,1,100,10,5); w=resample(resp,1,25,10,5);
traces=[v(41:40+n),w(41:40+n)];
qc=[numel(ppg)/100 numel(resp)/25 mean(hr) mean(ok) max(ibi) numel(l)*1500/numel(b)];
end

function y=sample(x,v,t)
assert(numel(x)>1,'Too few usable cycles');
y=interp1(x,v,min(max(t,x(1)),x(end)));
end

function loc=peaks(x,d,p)
% Suppress nearby maxima by height BEFORE rejecting low prominence peaks.
[height,loc,~,prom]=findpeaks(x);
[~,order]=sort(height,'descend');
keep=true(size(loc));
for i=order(:)'
    if ~keep(i), continue; end
    j=i-1;
    while j>0 && loc(i)-loc(j)<ceil(d), keep(j)=false; j=j-1; end
    j=i+1;
    while j<=numel(loc) && loc(j)-loc(i)<ceil(d), keep(j)=false; j=j+1; end
end
loc=loc(keep & prom>=p);
end

function y=band(x,fs,limits)
[z,p,g]=butter(3,2*limits/fs);
[sos,g]=zp2sos(z,p,g);
% Odd extension by 3*(order+1), then steady-state forward/backward IIR.
pad=21;
y=[2*x(1)-x(pad+1:-1:2);x;2*x(end)-x(end-1:-1:end-pad)];
for pass=1:2
    y=g*y;
    for row=1:size(sos,1)
        b=sos(row,1:3); a=sos(row,4:6);
        dc=sum(b)/sum(a);
        zi=[dc-b(1);b(3)-dc*a(3)];
        y=filter(b,a,y,zi*y(1));
    end
    y=flipud(y);
end
y=y(pad+1:end-pad);
end
