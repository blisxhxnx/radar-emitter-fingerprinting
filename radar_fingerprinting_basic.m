%% =========================================================
% DFS-Based Radar Emitter Fingerprinting (Toolbox-Free)
% =========================================================
clear; close all; clc;

%% -------------------------------
% PARAMETERS
% -------------------------------
N = 512;                 % Samples per period
n = 0:N-1;
SNR_dB = 10;             % Signal-to-Noise Ratio
numHarmonics = 10;       % Number of harmonics for fingerprint

%% -------------------------------
% RADAR SIGNAL GENERATION
% -------------------------------

% Radar A (mild imperfection)
xA = (1 + 0.1*sin(2*pi*3*n/N)) .* sin(2*pi*20*n/N);

% Radar B (stronger imperfection)
xB = (1 + 0.25*sin(2*pi*5*n/N)) .* sin(2*pi*20*n/N);

%% -------------------------------
% ADD GAUSSIAN NOISE MANUALLY
% -------------------------------

% Radar A noise
signalPowerA = mean(xA.^2);
noisePowerA = signalPowerA / (10^(SNR_dB/10));
xA = xA + sqrt(noisePowerA) * randn(size(xA));

% Radar B noise
signalPowerB = mean(xB.^2);
noisePowerB = signalPowerB / (10^(SNR_dB/10));
xB = xB + sqrt(noisePowerB) * randn(size(xB));

%% -------------------------------
% TIME-DOMAIN PLOTS
% -------------------------------
figure;
subplot(2,1,1);
plot(n, xA);
title('Radar A Time-Domain Signal');
xlabel('Sample Index'); ylabel('Amplitude');

subplot(2,1,2);
plot(n, xB);
title('Radar B Time-Domain Signal');
xlabel('Sample Index'); ylabel('Amplitude');

%% -------------------------------
% DFS COMPUTATION (MANUAL)
% -------------------------------
aA = zeros(1,N);
aB = zeros(1,N);

for k = 0:N-1
    for m = 0:N-1
        aA(k+1) = aA(k+1) + xA(m+1)*exp(-1j*2*pi*k*m/N);
        aB(k+1) = aB(k+1) + xB(m+1)*exp(-1j*2*pi*k*m/N);
    end
end

aA = aA / N;
aB = aB / N;

%% -------------------------------
% DFS MAGNITUDE SPECTRUM
% -------------------------------
figure;
stem(0:numHarmonics, abs(aA(1:numHarmonics+1)), 'filled');
hold on;
stem(0:numHarmonics, abs(aB(1:numHarmonics+1)), 'r','filled');
grid on;

title('DFS Harmonic Magnitude Spectrum');
xlabel('Harmonic Index (k)');
ylabel('|a_k|');
legend('Radar A','Radar B');

%% -------------------------------
% FINGERPRINT FEATURE EXTRACTION
% -------------------------------
% Ignore DC component (k = 0)
fingerprintA = abs(aA(2:numHarmonics+1));
fingerprintB = abs(aB(2:numHarmonics+1));

disp('Radar A Fingerprint:');
disp(fingerprintA);

disp('Radar B Fingerprint:');
disp(fingerprintB);

%% -------------------------------
% DISTANCE-BASED IDENTIFICATION
% -------------------------------
distance_AB = norm(fingerprintA - fingerprintB);
fprintf('Inter-Radar Distance = %.4f\n', distance_AB);

%% -------------------------------
% ROBUSTNESS TEST (SNR VARIATION)
% -------------------------------
SNR_values = [20 15 10 5];
distances = zeros(size(SNR_values));

for s = 1:length(SNR_values)
    SNR = SNR_values(s);

    % Noise for Radar A
    noisePA = mean(xA.^2) / (10^(SNR/10));
    xA_n = xA + sqrt(noisePA) * randn(size(xA));

    % Noise for Radar B
    noisePB = mean(xB.^2) / (10^(SNR/10));
    xB_n = xB + sqrt(noisePB) * randn(size(xB));

    % DFS again
    aA_n = zeros(1,N);
    aB_n = zeros(1,N);

    for k = 0:N-1
        for m = 0:N-1
            aA_n(k+1) = aA_n(k+1) + xA_n(m+1)*exp(-1j*2*pi*k*m/N);
            aB_n(k+1) = aB_n(k+1) + xB_n(m+1)*exp(-1j*2*pi*k*m/N);
        end
    end

    aA_n = aA_n / N;
    aB_n = aB_n / N;

    fA = abs(aA_n(2:numHarmonics+1));
    fB = abs(aB_n(2:numHarmonics+1));

    distances(s) = norm(fA - fB);
end

%% -------------------------------
% DISTANCE vs SNR PLOT
% -------------------------------
figure;
plot(SNR_values, distances, '-o','LineWidth',2);
grid on;
title('Radar Fingerprint Distance vs SNR');
xlabel('SNR (dB)');
ylabel('Euclidean Distance');

%% -------------------------------
% FFT COMPARISON (REFERENCE ONLY)
% -------------------------------
XA_fft = abs(fft(xA)/N);
XB_fft = abs(fft(xB)/N);

figure;
plot(XA_fft(1:numHarmonics),'b','LineWidth',1.5);
hold on;
plot(XB_fft(1:numHarmonics),'r','LineWidth',1.5);
grid on;

title('FFT Spectrum Comparison');
xlabel('Frequency Bin');
ylabel('Magnitude');
legend('Radar A','Radar B');

%% -------------------------------
% FINAL MESSAGE
% -------------------------------
disp('DFS-based radar fingerprinting completed successfully.');
