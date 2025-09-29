function [Q, R, P] = rqrcp(A, k, opts)
%RQRCP  Single-Sample Randomized QR with Column Pivoting.
%
%   [Q,R,P] = RQRCP(A, K) computes a rank-K randomized QRCP factorization
%   of A \in R^{m x n} following:
%       1) l = k + p (oversampling), draw Omega \in R^{l x m} with i.i.d. N(0,1)
%       2) B = Omega * A
%       3) [~,~,piv] = qr(B,'vector')       % column pivots from the sample
%       4) A1 = A(:, piv)
%       5) [Q, R11] = qr(A1(:,1:k), 0)      % thin QR on first k pivots
%       6) R12 = Q' * A1(:,k+1:end)
%          R = [R11, R12],  P = I(:, piv)
%
%   Outputs:
%     Q : m-by-k matrix with orthonormal columns
%     R : k-by-n truncated upper trapezoidal matrix
%     P : n-by-n permutation matrix so that  A*P ≈ Q*R
%
%   [Q,R,P] = RQRCP(A, K, OPTS) allows options:
%     OPTS.p         - oversampling parameter (default: 5)
%     OPTS.seed      - RNG seed for reproducibility (default: [])
%     OPTS.datatype  - 'like(A)' (default) or 'double' to force double RNG
%
%   Notes:
%   * Requires k << min(m,n). No power iterations are used in this single-sample
%     variant. For ill-conditioned spectra consider adding power iterations.
%   * If n == k, R12 is empty and R = R11.
%
%   Example:
%     A = randn(300, 200);
%     [Q,R,P] = rqrcp(A, 40, struct('p',10,'seed',1));
%     err = norm(A*P - Q*R, 'fro') / norm(A, 'fro')
%
%   See also: qr
%
%
%   If you're using this code, please cite the papers:
%   R. Xu, T. Wei, Y. Wei, et al.,
%   "QR decomposition of dual matrices and its application",
%   Applied Mathematics Letters, 2024, 156: 109144.
%
%   R. Xu, T. Wei, Y. Wei, et al.,
%   "QR Decomposition of Dual Matrices and its Application to Traveling
%   Wave Identification in the Brain",
%   arXiv preprint arXiv:2404.13525, 2024.
%
%   Written by Renjie Xu


    % --------------------------
    % Input validation
    % --------------------------
    arguments
        A {mustBeNumeric, mustBeNonempty}
        k (1,1) {mustBeInteger, mustBePositive}
        opts.p (1,1) {mustBeInteger, mustBeNonnegative} = 5
        opts.seed = []
        opts.datatype char {mustBeMember(opts.datatype, {'like(A)','double'})} = 'like(A)'
    end

    [m,n] = size(A);
    if k > min(m,n)
        error('rqrcp:RankTooLarge','k must be <= min(m,n).');
    end

    % --------------------------
    % Oversampling and RNG
    % --------------------------
    p = opts.p;
    l = min(m, k + p);              % sample rank (bounded by m)

    if ~isempty(opts.seed)
        rng(opts.seed);
    end

    % Draw Omega with the desired numeric type
    if strcmp(opts.datatype,'double')
        Omega = randn(l, m);
    else
        Omega = randn(l, m, 'like', A);
    end

    % --------------------------
    % 1-3) QRCP on the sample B = Omega * A
    % --------------------------
    B = Omega * A;                  % l x n
    % Get column pivots from B
    [~,~,piv] = qr(B, 'vector');    % piv is a permutation of 1:n

    % Build permutation matrix P \in R^{n x n}
    P = eye(n, 'like', A);
    P = P(:, piv);                  % columns permuted

    % --------------------------
    % 4-6) Thin QR on first k pivoted columns, finish R
    % --------------------------
    A1 = A * P;                     % = A(:,piv)
    % Thin QR on the first k columns
    [Q, R11] = qr(A1(:, 1:k), 0);   % Q: m x k, R11: k x k (upper triangular)

    if k < n
        R12 = Q' * A1(:, k+1:n);    % k x (n-k)
        R   = [R11, R12];           % k x n
    else
        R   = R11;                  % k == n
    end

    % Optional: enforce positive diagonal in R11 (canonical QR)
    % This keeps Q*D, R*D with D = diag(sign(diag(R11))).
    d = sign(diag(R11)); d(d==0) = 1;
    D = diag(d);
    Q = Q * D;
    if k < n
        R(:,1:k) = D * R(:,1:k);
    else
        R = D * R;
    end
end

% function [Q, R, P] = rqrcp(A,k)
% 
% [m,n] = size(A);
% l = k+5;
% O = randn(l,m);
% B = O*A;
% [~, ~, P] = qr(B);
% A1 = A*P;
% [Q,R11] = qr(A1(:,1:k),'econ');
% R12 = Q' * A1(:,k+1:n);
% R = [R11,R12];
% 
% 
% end