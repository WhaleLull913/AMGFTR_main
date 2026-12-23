function S_v = compute_Sv(X)
% Construct the weight matrix (a graph) for data.
% Inputs:
%   data - a data feature matrix with each row being an instance (data point), each column representing a feature
%   metric - the metric used to measure the distance between two instances
% Outputs:
%   affinity_matrix - a matrix representing the similarity between data points
%   distance_matrix - a matrix representing the distance (dissimilarity) between data points

[n, d] = size(X');
D = pdist2(X', X', 'squaredeuclidean');
sigma = MedianSigma(X);
S_v = exp(-D/(2*sigma^2));

end

