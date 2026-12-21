function same = same_hrf_design(saved,current)
% Onsets and timing must match; HRF convolution may vary at roundoff level.
same = false;
numeric_fields = {'X','basis'};
if ~all(isfield(saved,numeric_fields)) || ~all(isfield(current,numeric_fields)), return; end
if ~isequaln(rmfield(saved,numeric_fields),rmfield(current,numeric_fields)), return; end
for task = 1:numel(current)
    a = [saved(task).X {saved(task).basis}];
    b = [current(task).X {current(task).basis}];
    if ~isequal(numel(a),numel(b)) || ~all(cellfun(@within_roundoff,a,b)), return; end
end
same = true;
end

function yes = within_roundoff(a,b)
yes = isequal(size(a),size(b)) && all(abs(a-b)<=64*eps(max(1,abs(b))),'all');
end
