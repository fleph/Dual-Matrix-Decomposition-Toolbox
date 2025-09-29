function [L, U] = DLU(A, k)
%DLU  LU decomposition of a dual matrix  A = As + Ai*eps  (eps^2=0).
%      Implements Algorithm 4 (rank-k version).
%
% Input
%   A(:,:,1) = As ∈ R^{m×n}     -- standard part
%   A(:,:,2) = Ai ∈ R^{m×n}     -- dual part
%   k        = target rank (1 ≤ k ≤ min(m,n))
%
% Output
%   L(:,:,1) = Ls ∈ R^{m×k}  (lower trapezoidal)
%   U(:,:,1) = Us ∈ R^{k×n}  (upper trapezoidal)
%   L(:,:,2) = Li ∈ R^{m×k}
%   U(:,:,2) = Ui ∈ R^{k×n}
%
% Requires a factorizer:
%   [Ls, Us, prow, pcol] = randomizedLU(As, k+oversampling, k)
%
%   If you're using this code, please cite the paper:
%   R. Xu, Y. Wei, H. Yan, "LU decomposition and generalized
%   Autonne–Takagi decomposition of dual matrices and their applications",
%   Linear and Multilinear Algebra, 2025: 1–23.
%
%   Written by Renjie Xu


    % ---------- sizes ----------
    [m, n, s3] = size(A);
    if s3 ~= 2, error('DLU:badInput','A must be m×n×2.'); end
    if ~(isscalar(k) && k>=1 && k<=min(m,n))
        error('DLU:badRank','k must satisfy 1 ≤ k ≤ min(m,n).');
    end
    As = A(:,:,1);
    Ai = A(:,:,2);

    % ---------- Step 1: rank-k LU of As ----------
    [Ls, Us, prow, pcol] = randomizedLU(As, k+5, k); 

    
    prow = normalize_perm(prow, m);   % row permutation vector of length m
    pcol = normalize_perm(pcol, n);   % col permutation vector of length n

    
    Ls = Ls(:, 1:k);
    Us = Us(1:k, :);

    Aip = Ai(prow, pcol);

    
    Lsp = pinv(Ls);
    Usp = pinv(Us);
    ProjL = eye(m, 'like', As) - Ls*Lsp;     % (I - LsLs^†)
    ProjU = eye(n, 'like', As) - Usp*Us;     % (I - Us^†Us)
    Aip = Aip - ProjL * Aip * ProjU;

    
    % B = Ls^† Ai,   C = (I - LsLs^†) Ai Us^†
    B = Lsp * Aip;                       % k×n
    C = ProjL * Aip * Usp;               % m×k

    
    P = zeros(k, k, 'like', As);
    tolL = 10*eps(norm(Ls,'fro'));
    tolU = 10*eps(norm(Us,'fro'));

    
    if abs(Us(1,1)) > tolU
        P(2:k,1) = B(2:k,1) / Us(1,1);
    else
        P(2:k,1) = 0;
    end
    if abs(Ls(1,1)) > tolL
        P(1,2:k) = -C(1,2:k) / Ls(1,1);
    else
        P(1,2:k) = 0;
    end

    
    for i = 2:k-1
        
        rhs_col = B(i+1:k, i) - P(i+1:k, 1:i-1) * Us(1:i-1, i);
        pivU = Us(i,i);
        if abs(pivU) > tolU
            P(i+1:k, i) = rhs_col / pivU;
        else
            P(i+1:k, i) = 0;
        end

        
        rhs_row = -C(i, i+1:k) - Ls(i,1:i-1) * P(1:i-1, i+1:k);
        pivL = Ls(i,i);
        if abs(pivL) > tolL
            P(i, i+1:k) = rhs_row / pivL;
        else
            P(i, i+1:k) = 0;
        end
    end

    % ---------- Step 10–11: Li, Ui ----------
    Li = C + Ls * P;          % m×k
    Ui = B - P * Us;          % k×n

    L = zeros(m, k, 2, 'like', As);
    U = zeros(k, n, 2, 'like', As);

    L(prow, :, 1) = Ls;
    U(:, pcol, 1) = Us;

    L(prow, :, 2) = Li;
    U(:, pcol, 2) = Ui;
end

% ------------ helpers ------------
function pv = normalize_perm(p, n)
    if isvector(p)
        pv = p(:).';
        if numel(pv) ~= n, error('DLU:permSize','perm length mismatch.'); end
    else
        [~, pv] = max(p, [], 1);
        pv = pv(:).';
        if numel(pv) ~= n, error('DLU:permSize','perm size mismatch.'); end
    end
end

% function [L,U] = DLU(A,k)
% [m,n,~]=size(A);
% [L(:,:,1),U(:,:,1),P1,P2] = randomizedLU(A(:,:,1),k+5,k);
% Ai = A(:,:,2);
% Ai = Ai-(eye(m)-L(:,:,1)*pinv(L(:,:,1)))*Ai*(eye(n)-pinv(U(:,:,1))*U(:,:,1));
% Z = zeros(k,k);
% temp1 = pinv(L(:,:,1))*Ai(P1,P2);
% Z(2:end,1) = temp1(2:end,1)/U(1,1,1);
% for i =2:k-1
%     Z(i+1:end,i)=(temp1(i+1:end,i)-Z(i+1:end,1:i-1)*U(1:i-1,i,1))/U(i,i,1);
% end
% temp2 = (eye(m)-L(:,:,1)*pinv(L(:,:,1)))*Ai(P1,P2)*pinv(U(:,:,1));
% 
% Z(1,2:end) = -temp2(1,2:end)/L(1,1,1);
% 
%  for j = 2:k-1
% 
%  end
% 
% U(:,:,2) = temp1-Z*U(:,:,1);
% L(:,:,2) = temp2+L(:,:,1)*Z;
% end
