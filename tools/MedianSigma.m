function sigma = MedianSigma(X)
%MEDIANSIGMA Calcaulate sigma by the median value
%   Input parameter:
%       X    : Data matrix, d*n
%   
%   Output parameter:
%       sigma: Median of the EuDist2(X)

[~,n] = size(X);
D = EuDist2(X');
D = reshape(D,1,n*n);
sigma = sqrt(median(D)); %距离平方的中位数
end