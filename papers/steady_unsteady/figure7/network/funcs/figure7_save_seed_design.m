function figure7_save_seed_design(file, protocol_onsets, audit)
if nargin == 3
    save(file, 'audit', 'protocol_onsets', '-append');
else
    save(file, 'protocol_onsets', '-append');
end
end
