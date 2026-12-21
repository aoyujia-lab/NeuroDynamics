function ci=linear_ci(x)
% Linearly interpolate empirical quantiles at 1+(n-1)*p.
x=sort(x,1);
pos=1+(size(x,1)-1)*[.025;.975];
lo=floor(pos);
ci=x(lo,:)+(pos-lo).*(x(ceil(pos),:)-x(lo,:));
end
