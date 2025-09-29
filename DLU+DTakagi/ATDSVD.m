function [S, V] = ATDSVD(A)
%ATDSVD  Autonne–Takagi type dual singular value decomposition
%   Implements Algorithm 3 for dual symmetric matrices:
%       A = As + Ai * ε, with ε^2 = 0.
%
% Input:
%   A(:,:,1) = As ∈ R^{n×n}, symmetric
%   A(:,:,2) = Ai ∈ R^{n×n}
%
% Output:
%   S(:,:,1) = Σs ∈ R^{n×n}, diagonal of singular values
%   S(:,:,2) = Σi ∈ R^{n×n}, diagonal correction
%   V(:,:,1) = Vs ∈ R^{n×n}, unitary
%   V(:,:,2) = Vi ∈ R^{n×n}, correction
%
% Such that: A ≈ (Vs + Vi ε)(Σs + Σi ε)(Vs + Vi ε)^T
%
%
%   If you're using this code, please cite the paper:
%   R. Xu, Y. Wei, H. Yan, "LU decomposition and generalized
%   Autonne–Takagi decomposition of dual matrices and their applications",
%   Linear and Multilinear Algebra, 2025: 1–23.
%
%   Written by Renjie Xu

    % --------------------------
    % Step 1: SVD of As = W D W^T
    % --------------------------
    [W, Dmat] = eig((A(:,:,1) + A(:,:,1)')/2);   % ensure symmetry
    [d, idx] = sort(diag(Dmat), 'descend');      % eigenvalues sorted
    W = W(:, idx);
    D = diag(d);                                 % Σs

    % --------------------------
    % Step 2: Compute B = W^T * Ai * W
    % --------------------------
    B = W' * A(:,:,2) * W;                       % n×n, block-symmetric

    % --------------------------
    % Step 3: Build skew matrix Q
    % Q(i,j) =  B(i,j)/(λ_i - λ_j), Q(j,i) = -Q(i,j)
    % --------------------------
    n = length(d);
    Q = zeros(n, n);
    for i = 1:n-1
        for j = i+1:n
            denom = d(i) - d(j);
            if abs(denom) < 1e-14
                % handle near-degenerate eigenvalues
                Q(i,j) = 0;
                Q(j,i) = 0;
            else
                Q(i,j) = B(i,j) / denom;
                Q(j,i) = -Q(i,j);
            end
        end
    end

    % --------------------------
    % Step 4: For each block Bii, compute SVD
    % here we approximate: Θi = svd(Bii) on diagonals
    % --------------------------
    Theta = zeros(n,1);
    for i = 1:n
        Theta(i) = B(i,i);  % in dual setting just keep diagonal entries
    end

    % --------------------------
    % Step 5–6: Assemble Σ and V
    % --------------------------
    % Σ = D + diag(Θi) ε
    S = zeros(n,n,2);
    S(:,:,1) = D;
    S(:,:,2) = diag(Theta);

    % V = W + ε(-WQ)
    V = zeros(n,n,2);
    V(:,:,1) = W;
    V(:,:,2) = -W*Q;
end

% function [S,V] = ATDSVD(A)
% [n,~,~]= size(A);
% [W,D,~] = svd(A(:,:,1));
% D =diag(D);
% B = W'*A(:,:,2)*W;
% Q = zeros(n,n);
% for i = 1:n-1
%     for j = n-i:-1:1
%         Q(i,n-j+1)=B(i,n-j+1)/(D(i)-D(n-j+1));
%         Q(n-j+1,i)=-Q(i,n-j+1);
%     end
% end
% V(:,:,1)=W;
% V(:,:,2)=-W*Q;
% D = diag(D);
% S(:,:,1)=D;
% S(:,:,2)=Q*D+B+D*Q';
% end
