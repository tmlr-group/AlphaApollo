function alphaapollo_topology_propose(incumbent_path, strategy_path, candidate_path)
%ALPHAAPOLLO_TOPOLOGY_PROPOSE Produce one complete Agent-owned candidate.

incumbent = jsondecode(fileread(char(incumbent_path)));
strategy = jsondecode(fileread(char(strategy_path)));
action = rmfield(strategy, 'algorithm');
[density, metrics] = alphaapollo_topology_kernel( ...
    incumbent.problem, incumbent.density, action, true);
candidate = struct( ...
    'kind', 'matlab_topology_state', ...
    'problem', incumbent.problem, ...
    'iteration', incumbent.iteration + 1, ...
    'density', density, ...
    'metrics', metrics, ...
    'action', action);
write_json(candidate_path, candidate);
fprintf( ...
    'Wrote candidate.json: iteration=%d compliance=%.15g volume_fraction=%.15g\n', ...
    candidate.iteration, metrics.compliance, metrics.volume_fraction);
end


function write_json(path, value)
encoded = jsonencode(value);
file_id = fopen(char(path), 'w', 'n', 'UTF-8');
if file_id == -1
    error('AlphaApollo:CandidateFile', 'Could not open the candidate output file.');
end
cleanup = onCleanup(@() fclose(file_id));
written = fwrite(file_id, char(encoded), 'char');
if written ~= strlength(encoded)
    error('AlphaApollo:CandidateFile', 'Could not write the complete candidate.');
end
end
