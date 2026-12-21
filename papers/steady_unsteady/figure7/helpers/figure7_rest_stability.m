function stats = figure7_rest_stability(options)
% Supplementary Note 1. Linearize the unforced neural network with tonic drive.
arguments
    options.OutputDirectory (1,1) string = ""
end
paper=fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(paper);
setup_paths();
S=load(fullfile(paper,'figure7','network','averageConnectivity_Fpt.mat'),'Fpt');
W=10.^S.Fpt;
W(~isfinite(W))=0;
W(1:size(W,1)+1:end)=0;
W=(W+W')/2;
assert(isequal(size(W),[360 360]) && all(sum(W,2)>0));
W=W./sum(W,2);
modes=eig(full(W));
assert(max(abs(imag(modes)))<1e-7 && max(abs(sum(W,2)-1))<1e-10);
% Uniform fixed point. The four synaptic states are driven by pyramidal,
% excitatory, inhibitory and long-range firing, respectively.
sigmoid=@(v) 5./(1+exp(.56*(6-v)));
rate=[100;100;50;50];
gain=[325;325;1100;162.5];
dc=gain./rate.^2;
alpha=.5;
dt=.001;
beta=unique(round([0:1/60:.5, .100:.00025:.14],12));
rows=zeros(0,4);
grid=0:.0002:5;
for b=beta
    inh=@(z) sigmoid(33.75*dc(1)*z);
    exc=@(z) sigmoid(135*(dc(1)*z-b*dc(3)*inh(z)));
    residual=@(z) sigmoid(108*dc(2)*(2+exc(z))-33.75*dc(3)*inh(z)+135*alpha*dc(4)*z)-z;
    vals=residual(grid);
    brackets=find(vals(1:end-1).*vals(2:end)<0);
    roots=grid(vals==0);
    for k=brackets
        roots(end+1)=fzero(residual,grid(k:k+1)); %#ok<AGROW>
    end
    assert(~isempty(roots),'No equilibrium found at beta %.6g',b);
    for z=sort(roots)
        assert(abs(residual(z))<1e-9);
        firing=[z;exc(z);inh(z);z];
        slopes=.56*firing.*(1-firing/5);
        largest=-Inf;
        radius=0;
        for mode=real(modes(:))'
            H=[0 108 -33.75 135*alpha*mode; 135 0 -135*b 0; ...
               33.75 0 0 0; 0 108 -33.75 135*alpha*mode];
            % Coordinates: four potentials followed by their derivatives.
            J=[zeros(4) eye(4);diag(gain.*slopes)*H-diag(rate.^2) -2*diag(rate)];
            ev=eig(J);
            largest=max(largest,max(real(ev)));
            radius=max(radius,max(abs(1+dt*ev)));
        end
        rows(end+1,:)=[b z largest radius]; %#ok<AGROW>
    end
end
stats=array2table(rows,'VariableNames',{'Beta','Rest_firing','Max_real_eigenvalue','Euler_radius'});
out=options.OutputDirectory;
if out==""
    P=project_paths('roisignals0322_PSC');
    out=fullfile(P.results.figure_data,'Figure7','Supplement','Note1');
end
if ~isfolder(out), mkdir(out); end
writetable(stats,fullfile(out,'equilibria.tsv'),'FileType','text','Delimiter','\t');
end
