import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import argrelmax, argrelmin, find_peaks
import scipy.stats as stats
from dataclasses import dataclass
from typing import Tuple
from vmm.logger import get_logger

logger = get_logger()

@dataclass
class MaterialParams:
    """
    Immutable container for composite material properties used in strength calculations.

    Defines the mechanical properties needed for fiber-reinforced composite analysis,
    including elastic moduli, plasticity parameters, and geometric factors.

    Attributes:
        longitudinal_modulus: E1, elastic modulus parallel to fiber direction (MPa).
        transverse_modulus: E2, elastic modulus perpendicular to fibers (MPa).
        poisson_ratio: ν, ratio of transverse to longitudinal strain under axial loading.
        shear_modulus: G, resistance to shear deformation (MPa).
        tau_y: Yield stress in shear for plasticity model (MPa).
        K: Hardening coefficient for power-law plasticity.
        n: Hardening exponent for power-law plasticity (dimensionless).
        Vf: (Optional) 3D fiber volume fraction (dimensionless, 0-1).
        fiber_diameter: (Optional) Fiber diameter (same unit as kink width).

    Note:
        Power-law plasticity model: γ = τ/G + K(τ/τ_y)^n where γ is shear strain.
        Vf and fiber_diameter are required for kink band failure analysis.
    """
    longitudinal_modulus: float
    transverse_modulus: float
    poisson_ratio: float
    shear_modulus: float
    tau_y: float
    K: float
    n: float
    Vf: float = None
    fiber_diameter: float = None


# ---------------------------------------------------------------------------
# Shared constitutive-model kernels (power-law matrix plasticity + kinking)
#
# These small helpers capture the formulas that were previously duplicated
# across the compression-strength and kink-band routines, so the constitutive
# law lives in exactly one place.
# ---------------------------------------------------------------------------

def _shear_strain(tau, G, K, tau_y, n):
    """Power-law plasticity shear strain: γ = τ/G + K (τ/τ_y)^n."""
    return (tau / G) + K * (tau / tau_y) ** n


def _secant_shear_modulus(tau, gamma, G):
    """Secant shear modulus G_sec = τ/γ, with the γ=0 origin pinned to G."""
    with np.errstate(divide='ignore', invalid='ignore'):
        g_sec = tau / gamma
    g_sec[0] = G
    return g_sec


def _tangent_shear_modulus(tau, G, K, tau_y, n):
    """Tangent shear modulus G_tan = dτ/dγ = 1/(dγ/dτ), origin pinned to G."""
    with np.errstate(divide='ignore', invalid='ignore'):
        d_gamma_d_tau = 1 / G + K * n / tau_y * (tau / tau_y) ** (n - 1)
        g_tan = 1 / d_gamma_d_tau
    g_tan[0] = G
    return g_tan


def _axial_stress(tau, theta_rad, gamma):
    """Axial stress σ_x = τ / (θ + γ) for a single misalignment angle."""
    return tau / (theta_rad + gamma)


def _axial_compliance(theta_rad, gamma, g_sec, E1, E2, nu):
    """Axial compliance for a single misalignment angle (kinking model)."""
    return (1 / E1
            + (1 / E2) * (theta_rad + gamma) ** 4
            + (1 / g_sec - 2 * nu / E1) * (theta_rad + gamma) ** 2)


def estimate_compression_strength_from_profile(orientation_profile: np.ndarray,
                                               material_params: MaterialParams,
                                               maximum_shear_stress: float = 100.0,
                                               shear_stress_step_size: float = 0.1,
                                               maximum_axial_strain: float = 0.02,
                                               maximum_fiber_misalignment: float = 20,
                                               fiber_misalignment_step_size: float = 0.1,
                                               kink_width: float = None,
                                               gauge_length: float = None) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """
    Calculate compression strength from measured fiber orientation distribution.
    
    Implements a micromechanical model that accounts for fiber misalignment effects
    on composite compression strength. Uses power-law plasticity for matrix behavior
    and superposition of stress contributions from different misalignment angles.

    Args:
        orientation_profile: 3D array of fiber misalignment angles in degrees.
                           Should contain the actual measured orientation data.
        material_params: Complete set of material properties for the composite.
        maximum_shear_stress: Upper bound for shear stress integration (MPa).
        shear_stress_step_size: Resolution for shear stress discretization (MPa).
        maximum_axial_strain: Maximum compressive strain for analysis.
        maximum_fiber_misalignment: Upper bound for misalignment angle range (degrees).
        fiber_misalignment_step_size: Angular resolution for misalignment discretization (degrees).

    Returns:
        Tuple containing:
        - compression_strength: Peak compressive stress (MPa)
        - ultimate_strain: Strain at peak stress
        - stress_curve: Complete stress-strain curve array
        - strain_array: Corresponding strain values
        
    Raises:
        ValueError: If the misalignment range doesn't capture enough probability mass (< 99.9%).
        
    Note:
        Uses histogram analysis of the orientation profile to determine probability
        weights for different misalignment angles. Applies incremental loading with
        power-law matrix plasticity model.
    """
    logger.info(f"Computing compression strength from orientation profile: profile_shape={orientation_profile.shape}")
    logger.debug(f"Material params: E1={material_params.longitudinal_modulus}, E2={material_params.transverse_modulus}, G={material_params.shear_modulus}")
    logger.debug(f"Analysis params: max_shear_stress={maximum_shear_stress}, max_strain={maximum_axial_strain}, max_misalignment={maximum_fiber_misalignment}°")

    E1 = material_params.longitudinal_modulus
    E2 = material_params.transverse_modulus
    nu = material_params.poisson_ratio
    G = material_params.shear_modulus
    tau_y = material_params.tau_y
    K = material_params.K
    n = material_params.n

    shear_stress_array = np.linspace(0, maximum_shear_stress, int(maximum_shear_stress/shear_stress_step_size)+1)
    shear_strain_array = _shear_strain(shear_stress_array, G, K, tau_y, n)
    misalignment_array = np.linspace(0, maximum_fiber_misalignment, int(maximum_fiber_misalignment/fiber_misalignment_step_size)+1)

    # Secant shear modulus: G_sec = τ/γ
    secant_shear_modulus_array = _secant_shear_modulus(shear_stress_array, shear_strain_array, G)

    logger.debug(f"Discretization: n_shear_steps={len(shear_stress_array)}, n_misalignment_steps={len(misalignment_array)}")

    # Matrix initialization
    axial_stress_matrix = np.ndarray((misalignment_array.size, shear_stress_array.size))
    axial_compliance_matrix = np.ndarray((misalignment_array.size, shear_stress_array.size))

    for i, theta in enumerate(misalignment_array):
        theta_rad = np.deg2rad(theta)
        axial_stress_matrix[i, ...] = _axial_stress(shear_stress_array, theta_rad, shear_strain_array)
        axial_compliance_matrix[i, ...] = _axial_compliance(theta_rad, shear_strain_array, secant_shear_modulus_array, E1, E2, nu)

    # Replace NaN values with maximum value
    np.nan_to_num(axial_stress_matrix[0, :], copy=False)
    axial_stress_matrix[0, 0] = np.max(axial_stress_matrix[0, :])

    axial_strain_matrix = axial_stress_matrix*axial_compliance_matrix

    # Replace constant intervals of strain array with interpolated values
    # Zero fiber misalignment case
    maximum_axial_stress_value = np.max(axial_stress_matrix[0, :])
    maximum_axial_strain_value = axial_strain_matrix[0, np.argmax(axial_stress_matrix[0, :])]
    interpolation_function = interp1d(np.array([0, maximum_axial_strain_value]), np.array([0, maximum_axial_stress_value]), kind='linear', bounds_error=False, fill_value="extrapolate")
    constant_interval_strain_array = np.linspace(0, maximum_axial_strain, shear_stress_array.size)
    constant_interval_stress_array = interpolation_function(constant_interval_strain_array)
    axial_strain_matrix[0, :] = constant_interval_strain_array
    axial_stress_matrix[0, :] = constant_interval_stress_array

    # Non-zero fiber misalignment cases
    for i in range(1, len(misalignment_array)):
        maximum_argment = argrelmax(axial_strain_matrix[i, :])[0]
        minimum_argment = argrelmin(axial_strain_matrix[i, :])[0]
        if len(maximum_argment) == 0:
            interpolation_function = interp1d(axial_strain_matrix[i, :], axial_stress_matrix[i, :], kind='linear', bounds_error=False, fill_value="extrapolate")
            constant_interval_strain_array = np.linspace(0, maximum_axial_strain, shear_stress_array.size)
            constant_interval_stress_array = interpolation_function(constant_interval_strain_array)
            axial_strain_matrix[i, :] = constant_interval_strain_array
            axial_stress_matrix[i, :] = constant_interval_stress_array
        else:
            interpolation_function_left = interp1d(axial_strain_matrix[i, :maximum_argment[0]], axial_stress_matrix[i, :maximum_argment[0]], kind='linear', bounds_error=False, fill_value="extrapolate")
            interpolation_function_right = interp1d(axial_strain_matrix[i, minimum_argment[0]:], axial_stress_matrix[i, minimum_argment[0]:], kind='linear', bounds_error=False, fill_value="extrapolate")
            constant_interval_strain_array = np.linspace(0, maximum_axial_strain, shear_stress_array.size)
            for j, value in enumerate(constant_interval_strain_array):
                if value <= axial_strain_matrix[i, maximum_argment[0]]:
                    constant_interval_stress_array[j] = interpolation_function_left(value)
                else:
                    constant_interval_stress_array[j] = interpolation_function_right(value)
            axial_strain_matrix[i, :] = constant_interval_strain_array
            axial_stress_matrix[i, :] = constant_interval_stress_array

    # Probability distribution of fiber misalignment from measured data
    flatten_orientation_profile = orientation_profile.ravel()
    logger.debug(f"Orientation profile stats: mean={np.mean(flatten_orientation_profile):.2f}°, std={np.std(flatten_orientation_profile):.2f}°, range=[{np.min(flatten_orientation_profile):.2f}, {np.max(flatten_orientation_profile):.2f}]°")

    probability, bins = np.histogram(flatten_orientation_profile,
                                     bins=int(maximum_fiber_misalignment/fiber_misalignment_step_size),
                                     density=True, range=(0, maximum_fiber_misalignment))
    for i in range(len(probability)):
        probability[i] = probability[i]*fiber_misalignment_step_size

    total_probability = np.sum(probability)
    logger.debug(f"Probability distribution: total_probability={total_probability:.4f}")

    if total_probability < 0.999:
        logger.warning(f"Low total probability: {total_probability:.4f} < 0.999")
        raise ValueError(f"The range of fiber misalignment is too small. Total probability is {total_probability} less than 1.0.\nConsider using another profile.")
    
    # Weighted axial stress matrix
    weighted_axial_stress_matrix = np.copy(axial_stress_matrix)
    for i in range(1, len(misalignment_array)):
        weighted_axial_stress_matrix[i, :] = axial_stress_matrix[i, :]*probability[i-1]
    
    # Superposition of axial stress matrix
    superposition_axial_stress_array = np.ndarray(axial_stress_matrix.shape[1])
    for i in range(axial_stress_matrix.shape[1]):
        superposition_axial_stress_array[i] = np.sum(weighted_axial_stress_matrix[1:, i])
    axial_strain_array = np.linspace(0, maximum_axial_strain, shear_stress_array.size)

    # Apply kink width and gauge length correction if specified
    # ε̄_x = ε_x * (w_k/L_g) + σ_x/E_11 * (1 - w_k/L_g)
    if kink_width is not None and gauge_length is not None and gauge_length > 0:
        w_k_over_L_g = kink_width / gauge_length
        logger.debug(f"Applying kink correction: w_k={kink_width}, L_g={gauge_length}, ratio={w_k_over_L_g:.4f}")
        axial_strain_array = (axial_strain_array * w_k_over_L_g +
                              superposition_axial_stress_array / E1 * (1 - w_k_over_L_g))

    compression_strength = np.max(superposition_axial_stress_array)
    ultimate_strain = axial_strain_array[np.argmax(superposition_axial_stress_array)]
    logger.info(f"Compression strength (from profile) at maximum: σ_c={compression_strength:.2f} MPa, ε_ult={ultimate_strain:.4f}")

    return compression_strength, ultimate_strain, superposition_axial_stress_array, axial_strain_array

def estimate_compression_strength(initial_misalignment: float,
                         standard_deviation: float,
                         material_params: MaterialParams,
                         maximum_shear_stress: float = 100.0,
                         shear_stress_step_size: float = 0.1,
                         maximum_axial_strain: float = 0.02,
                         maximum_fiber_misalignment: float = 20,
                         fiber_misalignment_step_size: float = 0.1,
                         kink_width: float = None,
                         gauge_length: float = None) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """
    Calculate compression strength assuming Gaussian distribution of fiber misalignment.
    
    Theoretical model variant that uses a normal distribution to describe fiber
    misalignment rather than measured data. Applies symmetric probability weights
    for positive and negative misalignment angles around the mean.

    Args:
        initial_misalignment: Mean fiber misalignment angle in degrees.
        standard_deviation: Standard deviation of misalignment distribution in degrees.
        material_params: Complete set of material properties for the composite.
        maximum_shear_stress: Upper bound for shear stress integration (MPa).
        shear_stress_step_size: Resolution for shear stress discretization (MPa).
        maximum_axial_strain: Maximum compressive strain for analysis.
        maximum_fiber_misalignment: Upper bound for misalignment angle range (degrees).
        fiber_misalignment_step_size: Angular resolution for misalignment discretization (degrees).

    Returns:
        Tuple containing:
        - compression_strength: Peak compressive stress (MPa)
        - ultimate_strain: Strain at peak stress
        - stress_curve: Complete stress-strain curve array
        - strain_array: Corresponding strain values

    Raises:
        ValueError: If the misalignment range doesn't capture enough probability mass (< 99.9%).

    Note:
        Uses scipy.stats.norm.cdf for probability calculations. Considers both positive
        and negative misalignments symmetrically around the mean value. Requires larger
        misalignment range for highly dispersed distributions.
    """
    logger.info(f"Computing compression strength with Gaussian distribution: mean={initial_misalignment:.2f}°, std={standard_deviation:.2f}°")
    logger.debug(f"Material params: E1={material_params.longitudinal_modulus}, E2={material_params.transverse_modulus}, G={material_params.shear_modulus}")
    logger.debug(f"Analysis params: max_shear_stress={maximum_shear_stress}, max_strain={maximum_axial_strain}, max_misalignment={maximum_fiber_misalignment}°")

    E1 = material_params.longitudinal_modulus
    E2 = material_params.transverse_modulus
    nu = material_params.poisson_ratio
    G = material_params.shear_modulus
    tau_y = material_params.tau_y
    K = material_params.K
    n = material_params.n

    shear_stress_array = np.linspace(0, maximum_shear_stress, int(maximum_shear_stress/shear_stress_step_size)+1)
    shear_strain_array = _shear_strain(shear_stress_array, G, K, tau_y, n)
    misalignment_array = np.linspace(0, maximum_fiber_misalignment, int(maximum_fiber_misalignment/fiber_misalignment_step_size)+1)

    # Secant shear modulus: G_sec = τ/γ
    secant_shear_modulus_array = _secant_shear_modulus(shear_stress_array, shear_strain_array, G)

    logger.debug(f"Discretization: n_shear_steps={len(shear_stress_array)}, n_misalignment_steps={len(misalignment_array)}")

    # Matrix initialization
    axial_stress_matrix = np.ndarray((misalignment_array.size, shear_stress_array.size))
    axial_compliance_matrix = np.ndarray((misalignment_array.size, shear_stress_array.size))

    for i, theta in enumerate(misalignment_array):
        theta_rad = np.deg2rad(theta)
        axial_stress_matrix[i, ...] = _axial_stress(shear_stress_array, theta_rad, shear_strain_array)
        axial_compliance_matrix[i, ...] = _axial_compliance(theta_rad, shear_strain_array, secant_shear_modulus_array, E1, E2, nu)

    # Replace NaN values with maximum value
    np.nan_to_num(axial_stress_matrix[0, :], copy=False)
    axial_stress_matrix[0, 0] = np.max(axial_stress_matrix[0, :])

    axial_strain_matrix = axial_stress_matrix*axial_compliance_matrix

    # Replace constant intervals of strain array with interpolated values
    # Zero fiber misalignment case
    maximum_axial_stress_value = np.max(axial_stress_matrix[0, :])
    maximum_axial_strain_value = axial_strain_matrix[0, np.argmax(axial_stress_matrix[0, :])]
    interpolation_function = interp1d(np.array([0, maximum_axial_strain_value]), np.array([0, maximum_axial_stress_value]), kind='linear', bounds_error=False, fill_value="extrapolate")
    constant_interval_strain_array = np.linspace(0, maximum_axial_strain, shear_stress_array.size)
    constant_interval_stress_array = interpolation_function(constant_interval_strain_array)
    axial_strain_matrix[0, :] = constant_interval_strain_array
    axial_stress_matrix[0, :] = constant_interval_stress_array

    # Non-zero fiber misalignment cases
    for i in range(1, len(misalignment_array)):
        maximum_argment = argrelmax(axial_strain_matrix[i, :])[0]
        minimum_argment = argrelmin(axial_strain_matrix[i, :])[0]
        if len(maximum_argment) == 0:
            interpolation_function = interp1d(axial_strain_matrix[i, :], axial_stress_matrix[i, :], kind='linear', bounds_error=False, fill_value="extrapolate")
            constant_interval_strain_array = np.linspace(0, maximum_axial_strain, shear_stress_array.size)
            constant_interval_stress_array = interpolation_function(constant_interval_strain_array)
            axial_strain_matrix[i, :] = constant_interval_strain_array
            axial_stress_matrix[i, :] = constant_interval_stress_array
        else:
            interpolation_function_left = interp1d(axial_strain_matrix[i, :maximum_argment[0]], axial_stress_matrix[i, :maximum_argment[0]], kind='linear', bounds_error=False, fill_value="extrapolate")
            interpolation_function_right = interp1d(axial_strain_matrix[i, minimum_argment[0]:], axial_stress_matrix[i, minimum_argment[0]:], kind='linear', bounds_error=False, fill_value="extrapolate")
            constant_interval_strain_array = np.linspace(0, maximum_axial_strain, shear_stress_array.size)
            for j, value in enumerate(constant_interval_strain_array):
                if value <= axial_strain_matrix[i, maximum_argment[0]]:
                    constant_interval_stress_array[j] = interpolation_function_left(value)
                else:
                    constant_interval_stress_array[j] = interpolation_function_right(value)
            axial_strain_matrix[i, :] = constant_interval_strain_array
            axial_stress_matrix[i, :] = constant_interval_stress_array

    # Probability distribution of fiber misalignment
    mean_value = np.deg2rad(initial_misalignment)
    std_value = np.deg2rad(standard_deviation)

    if standard_deviation == 0:
        # Delta distribution: concentrate all probability at initial_misalignment
        idx = np.argmin(np.abs(misalignment_array - initial_misalignment))
        probabilties_right_array = np.zeros(len(misalignment_array) - 1)
        probabilties_left_array = np.zeros(len(misalignment_array) - 1)
        if idx == 0:
            probabilty_center = 1.0
        else:
            probabilties_right_array[idx - 1] = 0.5
            probabilties_left_array[idx - 1] = 0.5
            probabilty_center = 0.0
        total_probability = 1.0
    else:
        # Right-side (positive misalignments)
        probabilties_right_array = []
        for i in range(1, len(misalignment_array)):
            probabilty = stats.norm.cdf(np.deg2rad(misalignment_array[i]+fiber_misalignment_step_size/2), mean_value, std_value)\
                       - stats.norm.cdf(np.deg2rad(misalignment_array[i]-fiber_misalignment_step_size/2), mean_value, std_value)
            probabilties_right_array.append(probabilty)
        probabilties_right_array = np.array(probabilties_right_array)

        # Left-side (negative misalignments)
        probabilties_left_array = []
        for i in range(1, len(misalignment_array)):
            probabilty = stats.norm.cdf(np.deg2rad(-misalignment_array[i]+fiber_misalignment_step_size/2), mean_value, std_value)\
                       - stats.norm.cdf(np.deg2rad(-misalignment_array[i]-fiber_misalignment_step_size/2), mean_value, std_value)
            probabilties_left_array.append(probabilty)
        probabilties_left_array = np.array(probabilties_left_array)

        # Center (near-zero misalignments)
        probabilty_center = stats.norm.cdf(np.deg2rad(fiber_misalignment_step_size/2), mean_value, std_value)\
                            - stats.norm.cdf(np.deg2rad(-fiber_misalignment_step_size/2), mean_value, std_value)

        total_probability = np.sum(probabilties_right_array) + np.sum(probabilties_left_array) + probabilty_center
        logger.debug(f"Probability distribution: total_probability={total_probability:.4f}")

        if total_probability < 0.999:
            logger.warning(f"Low total probability: {total_probability:.4f} < 0.999")
            raise ValueError(f"The range of fiber misalignment is too small. Total probability is {total_probability} less than 1.0.\nPlease increase the range of fiber misalignment.")

    # Weighted axial stress matrix
    weighted_axial_stress_matrix_right = np.copy(axial_stress_matrix)
    weighted_axial_stress_matrix_left = np.copy(axial_stress_matrix)

    for i in range(1, len(misalignment_array)):
        weighted_axial_stress_matrix_right[i, :] = axial_stress_matrix[i, :]*probabilties_right_array[i-1]
    for i in range(1, len(misalignment_array)):
        weighted_axial_stress_matrix_left[i, :] = axial_stress_matrix[i, :]*probabilties_left_array[i-1]
    weighted_axial_stress_center = axial_stress_matrix[0, :]*probabilty_center

    # Superposition of axial stress matrix (ε-space)
    superposition_axial_stress_array = np.ndarray(axial_stress_matrix.shape[1])
    for i in range(axial_stress_matrix.shape[1]):
        superposition_axial_stress_array[i] = np.sum(weighted_axial_stress_matrix_right[1:, i]) + np.sum(weighted_axial_stress_matrix_left[1:, i])
    superposition_axial_stress_array += weighted_axial_stress_center
    axial_strain_array = np.linspace(0, maximum_axial_strain, shear_stress_array.size)

    # Apply kink width and gauge length correction if specified
    # ε̄_x = ε_x * (w_k/L_g) + σ_x/E_11 * (1 - w_k/L_g)
    if kink_width is not None and gauge_length is not None and gauge_length > 0:
        w_k_over_L_g = kink_width / gauge_length
        logger.debug(f"Applying kink correction: w_k={kink_width}, L_g={gauge_length}, ratio={w_k_over_L_g:.4f}")
        axial_strain_array = (axial_strain_array * w_k_over_L_g +
                              superposition_axial_stress_array / E1 * (1 - w_k_over_L_g))

    if not find_peaks(superposition_axial_stress_array)[0].size == 0:
        compression_strength_index = find_peaks(superposition_axial_stress_array)[0][0]
        compression_strength = superposition_axial_stress_array[compression_strength_index]
        ultimate_strain = axial_strain_array[compression_strength_index]
        logger.info(f"Compression strength (Gaussian) found at peak: σ_c={compression_strength:.2f} MPa, ε_ult={ultimate_strain:.4f}")
    else:
        compression_strength = np.max(superposition_axial_stress_array)
        ultimate_strain = axial_strain_array[np.argmax(superposition_axial_stress_array)]
        logger.info(f"Compression strength (Gaussian) at maximum: σ_c={compression_strength:.2f} MPa, ε_ult={ultimate_strain:.4f}")

    # Log the shear strain (gamma) at 1σ misalignment angle corresponding to the CS peak
    theta_1sigma = initial_misalignment + standard_deviation
    theta_1sigma_rad = np.deg2rad(theta_1sigma)
    axial_stress_1sigma = _axial_stress(shear_stress_array, theta_1sigma_rad, shear_strain_array)
    axial_compliance_1sigma = _axial_compliance(theta_1sigma_rad, shear_strain_array, secant_shear_modulus_array, E1, E2, nu)
    axial_strain_1sigma = axial_stress_1sigma * axial_compliance_1sigma
    max_strain_arg = argrelmax(axial_strain_1sigma)[0]
    search_end = max_strain_arg[0] if len(max_strain_arg) > 0 else len(axial_strain_1sigma)
    idx_1sigma = np.argmin(np.abs(axial_strain_1sigma[:search_end] - ultimate_strain))
    gamma_at_1sigma = shear_strain_array[idx_1sigma]
    tau_at_1sigma = shear_stress_array[idx_1sigma]
    logger.info(f"Shear strain at 1σ misalignment (θ={theta_1sigma:.2f}°): "
                f"γ={gamma_at_1sigma:.6f}, τ={tau_at_1sigma:.2f} MPa")

    return compression_strength, ultimate_strain, superposition_axial_stress_array, axial_strain_array


def compute_critical_stress(material_params: MaterialParams,
                            kink_width: float,
                            maximum_shear_stress: float = 100.0,
                            shear_stress_step_size: float = 0.1,
                            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute critical stress σ_cr as a function of shear strain for a given kink width.

    σ_cr(γ) = G_tan(γ) + (π² V_f^2D E_f / 12) · (d_f / w)²

    where G_tan = dτ/dγ is the tangent shear modulus from the power-law plasticity model.

    Args:
        material_params: Material properties (must include Vf and fiber_diameter).
        kink_width: Kink band width (same unit as fiber_diameter).
        maximum_shear_stress: Upper bound for shear stress discretization (MPa).
        shear_stress_step_size: Resolution for shear stress discretization (MPa).

    Returns:
        Tuple containing:
        - critical_stress_array: σ_cr values (MPa)
        - shear_strain_array: Corresponding shear strain values
        - shear_stress_array: Corresponding shear stress values

    Raises:
        ValueError: If material_params is missing Vf or fiber_diameter.
    """
    if material_params.Vf is None or material_params.fiber_diameter is None:
        raise ValueError("MaterialParams must include Vf and fiber_diameter for critical stress calculation.")

    Vf = material_params.Vf
    fiber_diameter = material_params.fiber_diameter
    E1 = material_params.longitudinal_modulus
    G = material_params.shear_modulus
    tau_y = material_params.tau_y
    K = material_params.K
    n = material_params.n

    # Derived parameters
    tm = fiber_diameter * (np.sqrt(np.pi / (2 * np.sqrt(3) * Vf)) - 1)
    Vf_2D = fiber_diameter / (fiber_diameter + tm)
    Ef = E1 / Vf

    shear_stress_array = np.linspace(0, maximum_shear_stress,
                                     int(maximum_shear_stress / shear_stress_step_size) + 1)
    shear_strain_array = _shear_strain(shear_stress_array, G, K, tau_y, n)

    # Tangent shear modulus: G_tan = dτ/dγ = 1 / (dγ/dτ)
    tangent_shear_modulus_array = _tangent_shear_modulus(shear_stress_array, G, K, tau_y, n)

    coefficient = (np.pi ** 2 * Vf_2D * Ef) / 12
    critical_stress_array = tangent_shear_modulus_array + coefficient * (fiber_diameter / kink_width) ** 2

    logger.info(f"Critical stress computed: w={kink_width}, Vf_2D={Vf_2D:.4f}, Ef={Ef:.1f} MPa, "
                f"σ_cr range=[{critical_stress_array[-1]:.1f}, {critical_stress_array[0]:.1f}] MPa")

    return critical_stress_array, shear_strain_array, shear_stress_array


def estimate_tangent_kink_width(initial_misalignment: float,
                                standard_deviation: float,
                                material_params: MaterialParams,
                                maximum_shear_stress: float = 100.0,
                                shear_stress_step_size: float = 0.1,
                                maximum_axial_strain: float = 0.02,
                                maximum_fiber_misalignment: float = 20,
                                fiber_misalignment_step_size: float = 0.1) -> dict:
    """
    Estimate the tangent kink band width where σ_cr and σ_x are tangent in ε-space.

    Finds the kink width w such that σ_cr(ε_x) = E[G_tan](ε_x) + C(w) touches
    the superposition stress σ_x(ε_x) at exactly one point (tangent condition).

    The tangent point occurs at the maximum of (σ_x - E[G_tan]), giving:
        w = d_f · √(coeff / max(σ_x - E[G_tan]))

    Args:
        initial_misalignment: Mean fiber misalignment angle in degrees.
        standard_deviation: Standard deviation of misalignment distribution in degrees.
        material_params: Material properties (must include Vf and fiber_diameter).
        maximum_shear_stress: Upper bound for shear stress integration (MPa).
        shear_stress_step_size: Resolution for shear stress discretization (MPa).
        maximum_axial_strain: Maximum compressive strain for analysis.
        maximum_fiber_misalignment: Upper bound for misalignment angle range (degrees).
        fiber_misalignment_step_size: Angular resolution for misalignment discretization (degrees).

    Returns:
        dict with keys:
        - tangent_kink_width: Kink width where σ_cr and σ_x are tangent
        - tangent_strain: Axial strain at the tangent point
        - tangent_stress: Axial stress at the tangent point
        - compression_strength: Peak compressive stress (MPa)
        - ultimate_strain: Strain at peak stress
        - axial_stress_array: Superposition stress in ε-space (MPa)
        - axial_strain_array: Corresponding axial strain values
        - expected_g_tan_array: E[G_tan] in ε-space (MPa)
        - critical_stress_array: σ_cr at tangent kink width in ε-space (MPa)

    Raises:
        ValueError: If material_params is missing Vf or fiber_diameter.
        ValueError: If σ_x never exceeds E[G_tan].
    """
    if material_params.Vf is None or material_params.fiber_diameter is None:
        raise ValueError("MaterialParams must include Vf and fiber_diameter for kink band analysis.")

    logger.info(f"Estimating tangent kink width: mean={initial_misalignment:.2f}°, std={standard_deviation:.2f}°")

    E1 = material_params.longitudinal_modulus
    E2 = material_params.transverse_modulus
    nu = material_params.poisson_ratio
    G = material_params.shear_modulus
    tau_y = material_params.tau_y
    K = material_params.K
    n = material_params.n
    Vf = material_params.Vf
    fiber_diameter = material_params.fiber_diameter

    # Derived parameters
    tm = fiber_diameter * (np.sqrt(np.pi / (2 * np.sqrt(3) * Vf)) - 1)
    Vf_2D = fiber_diameter / (fiber_diameter + tm)
    Ef = E1 / Vf
    coefficient = (np.pi ** 2 * Vf_2D * Ef) / 12

    shear_stress_array = np.linspace(0, maximum_shear_stress, int(maximum_shear_stress/shear_stress_step_size)+1)
    shear_strain_array = _shear_strain(shear_stress_array, G, K, tau_y, n)
    misalignment_array = np.linspace(0, maximum_fiber_misalignment, int(maximum_fiber_misalignment/fiber_misalignment_step_size)+1)

    # Secant shear modulus
    secant_shear_modulus_array = _secant_shear_modulus(shear_stress_array, shear_strain_array, G)

    # Matrix initialization
    axial_stress_matrix = np.ndarray((misalignment_array.size, shear_stress_array.size))
    axial_compliance_matrix = np.ndarray((misalignment_array.size, shear_stress_array.size))

    for i, theta in enumerate(misalignment_array):
        theta_rad = np.deg2rad(theta)
        axial_stress_matrix[i, ...] = _axial_stress(shear_stress_array, theta_rad, shear_strain_array)
        axial_compliance_matrix[i, ...] = _axial_compliance(theta_rad, shear_strain_array, secant_shear_modulus_array, E1, E2, nu)

    np.nan_to_num(axial_stress_matrix[0, :], copy=False)
    axial_stress_matrix[0, 0] = np.max(axial_stress_matrix[0, :])

    axial_strain_matrix = axial_stress_matrix*axial_compliance_matrix

    # Tangent shear modulus
    tangent_shear_modulus_array = _tangent_shear_modulus(shear_stress_array, G, K, tau_y, n)

    # G_tan matrix for ε-space interpolation
    g_tan_matrix = np.tile(tangent_shear_modulus_array, (misalignment_array.size, 1))

    # ε-space interpolation (zero misalignment)
    maximum_axial_stress_value = np.max(axial_stress_matrix[0, :])
    maximum_axial_strain_value = axial_strain_matrix[0, np.argmax(axial_stress_matrix[0, :])]
    interpolation_function = interp1d(np.array([0, maximum_axial_strain_value]), np.array([0, maximum_axial_stress_value]), kind='linear', bounds_error=False, fill_value="extrapolate")
    g_tan_interp_function = interp1d(np.array([0, maximum_axial_strain_value]), np.array([G, g_tan_matrix[0, np.argmax(axial_stress_matrix[0, :])]]), kind='linear', bounds_error=False, fill_value="extrapolate")
    constant_interval_strain_array = np.linspace(0, maximum_axial_strain, shear_stress_array.size)
    constant_interval_stress_array = interpolation_function(constant_interval_strain_array)
    axial_strain_matrix[0, :] = constant_interval_strain_array
    axial_stress_matrix[0, :] = constant_interval_stress_array
    g_tan_matrix[0, :] = g_tan_interp_function(constant_interval_strain_array)

    # ε-space interpolation (non-zero misalignment)
    for i in range(1, len(misalignment_array)):
        maximum_argment = argrelmax(axial_strain_matrix[i, :])[0]
        minimum_argment = argrelmin(axial_strain_matrix[i, :])[0]
        if len(maximum_argment) == 0:
            interpolation_function = interp1d(axial_strain_matrix[i, :], axial_stress_matrix[i, :], kind='linear', bounds_error=False, fill_value="extrapolate")
            g_tan_interp_function = interp1d(axial_strain_matrix[i, :], g_tan_matrix[i, :], kind='linear', bounds_error=False, fill_value="extrapolate")
            constant_interval_strain_array = np.linspace(0, maximum_axial_strain, shear_stress_array.size)
            constant_interval_stress_array = interpolation_function(constant_interval_strain_array)
            axial_strain_matrix[i, :] = constant_interval_strain_array
            axial_stress_matrix[i, :] = constant_interval_stress_array
            g_tan_matrix[i, :] = g_tan_interp_function(constant_interval_strain_array)
        else:
            interpolation_function_left = interp1d(axial_strain_matrix[i, :maximum_argment[0]], axial_stress_matrix[i, :maximum_argment[0]], kind='linear', bounds_error=False, fill_value="extrapolate")
            interpolation_function_right = interp1d(axial_strain_matrix[i, minimum_argment[0]:], axial_stress_matrix[i, minimum_argment[0]:], kind='linear', bounds_error=False, fill_value="extrapolate")
            g_tan_interp_left = interp1d(axial_strain_matrix[i, :maximum_argment[0]], g_tan_matrix[i, :maximum_argment[0]], kind='linear', bounds_error=False, fill_value="extrapolate")
            g_tan_interp_right = interp1d(axial_strain_matrix[i, minimum_argment[0]:], g_tan_matrix[i, minimum_argment[0]:], kind='linear', bounds_error=False, fill_value="extrapolate")
            constant_interval_strain_array = np.linspace(0, maximum_axial_strain, shear_stress_array.size)
            constant_interval_g_tan_array = np.zeros_like(constant_interval_strain_array)
            for j, value in enumerate(constant_interval_strain_array):
                if value <= axial_strain_matrix[i, maximum_argment[0]]:
                    constant_interval_stress_array[j] = interpolation_function_left(value)
                    constant_interval_g_tan_array[j] = g_tan_interp_left(value)
                else:
                    constant_interval_stress_array[j] = interpolation_function_right(value)
                    constant_interval_g_tan_array[j] = g_tan_interp_right(value)
            axial_strain_matrix[i, :] = constant_interval_strain_array
            axial_stress_matrix[i, :] = constant_interval_stress_array
            g_tan_matrix[i, :] = constant_interval_g_tan_array

    # Probability distribution (Gaussian)
    mean_value = np.deg2rad(initial_misalignment)
    std_value = np.deg2rad(standard_deviation)

    probabilties_right_array = np.array([
        stats.norm.cdf(np.deg2rad(misalignment_array[i]+fiber_misalignment_step_size/2), mean_value, std_value)
        - stats.norm.cdf(np.deg2rad(misalignment_array[i]-fiber_misalignment_step_size/2), mean_value, std_value)
        for i in range(1, len(misalignment_array))
    ])
    probabilties_left_array = np.array([
        stats.norm.cdf(np.deg2rad(-misalignment_array[i]+fiber_misalignment_step_size/2), mean_value, std_value)
        - stats.norm.cdf(np.deg2rad(-misalignment_array[i]-fiber_misalignment_step_size/2), mean_value, std_value)
        for i in range(1, len(misalignment_array))
    ])
    probabilty_center = stats.norm.cdf(np.deg2rad(fiber_misalignment_step_size/2), mean_value, std_value)\
                        - stats.norm.cdf(np.deg2rad(-fiber_misalignment_step_size/2), mean_value, std_value)

    total_probability = np.sum(probabilties_right_array) + np.sum(probabilties_left_array) + probabilty_center
    if total_probability < 0.999:
        raise ValueError(f"The range of fiber misalignment is too small. Total probability is {total_probability}.")

    # Superposition (ε-space)
    weighted_right = np.copy(axial_stress_matrix)
    weighted_left = np.copy(axial_stress_matrix)
    for i in range(1, len(misalignment_array)):
        weighted_right[i, :] = axial_stress_matrix[i, :] * probabilties_right_array[i-1]
        weighted_left[i, :] = axial_stress_matrix[i, :] * probabilties_left_array[i-1]
    weighted_center = axial_stress_matrix[0, :] * probabilty_center

    superposition_axial_stress_array = np.zeros(axial_stress_matrix.shape[1])
    for i in range(axial_stress_matrix.shape[1]):
        superposition_axial_stress_array[i] = np.sum(weighted_right[1:, i]) + np.sum(weighted_left[1:, i])
    superposition_axial_stress_array += weighted_center

    # Expected G_tan in ε-space (harmonic mean): Ḡ'₁₂ = 1 / Σ (P_i / G'₁₂_i)
    compliance_sum = np.zeros(axial_stress_matrix.shape[1])
    for i in range(1, len(misalignment_array)):
        compliance_sum += (probabilties_right_array[i-1] + probabilties_left_array[i-1]) / g_tan_matrix[i, :]
    compliance_sum += probabilty_center / g_tan_matrix[0, :]
    expected_g_tan_array = 1.0 / compliance_sum
    axial_strain_array = np.linspace(0, maximum_axial_strain, shear_stress_array.size)

    # CS peak
    peaks = find_peaks(superposition_axial_stress_array)[0]
    if len(peaks) > 0:
        compression_strength_index = peaks[0]
        compression_strength = superposition_axial_stress_array[compression_strength_index]
        ultimate_strain = axial_strain_array[compression_strength_index]
    else:
        compression_strength = np.max(superposition_axial_stress_array)
        ultimate_strain = axial_strain_array[np.argmax(superposition_axial_stress_array)]
    logger.info(f"Compression strength: σ_c={compression_strength:.2f} MPa, ε_ult={ultimate_strain:.4f}")

    # Tangent kink width: max(σ_x - E[G_tan]) determines the tangent condition
    diff_array = superposition_axial_stress_array - expected_g_tan_array
    tangent_index = np.argmax(diff_array)
    max_diff = diff_array[tangent_index]

    if max_diff <= 0:
        raise ValueError("σ_x never exceeds E[G_tan] — no valid kink width.")

    tangent_kink_width = fiber_diameter * np.sqrt(coefficient / max_diff)
    tangent_strain = axial_strain_array[tangent_index]
    tangent_stress = superposition_axial_stress_array[tangent_index]

    # σ_cr at the tangent kink width
    critical_stress_array = expected_g_tan_array + coefficient * (fiber_diameter / tangent_kink_width) ** 2

    logger.info(f"Tangent kink width: w={tangent_kink_width:.6f}, "
                f"tangent at ε_x={tangent_strain:.6f}, σ_x={tangent_stress:.2f} MPa")

    # Shear strain at kink onset for θ = mean + 1σ
    theta_1sigma = initial_misalignment + standard_deviation
    theta_1sigma_rad = np.deg2rad(theta_1sigma)
    axial_stress_1sigma = _axial_stress(shear_stress_array, theta_1sigma_rad, shear_strain_array)
    axial_compliance_1sigma = _axial_compliance(theta_1sigma_rad, shear_strain_array, secant_shear_modulus_array, E1, E2, nu)
    axial_strain_1sigma = axial_stress_1sigma * axial_compliance_1sigma
    max_strain_arg = argrelmax(axial_strain_1sigma)[0]
    search_end = max_strain_arg[0] if len(max_strain_arg) > 0 else len(axial_strain_1sigma)
    idx_kink = np.argmin(np.abs(axial_strain_1sigma[:search_end] - tangent_strain))
    gamma_at_kink = shear_strain_array[idx_kink]
    tau_at_kink = shear_stress_array[idx_kink]
    logger.info(f"Shear strain at kink onset (θ=1σ={theta_1sigma:.2f}°): "
                f"γ={gamma_at_kink:.6f}, τ={tau_at_kink:.2f} MPa")

    return {
        "tangent_kink_width": tangent_kink_width,
        "tangent_strain": tangent_strain,
        "tangent_stress": tangent_stress,
        "compression_strength": compression_strength,
        "ultimate_strain": ultimate_strain,
        "axial_stress_array": superposition_axial_stress_array,
        "axial_strain_array": axial_strain_array,
        "expected_g_tan_array": expected_g_tan_array,
        "critical_stress_array": critical_stress_array,
    }


def estimate_tangent_kink_width_from_profile(orientation_profile: np.ndarray,
                                             material_params: MaterialParams,
                                             maximum_shear_stress: float = 100.0,
                                             shear_stress_step_size: float = 0.1,
                                             maximum_axial_strain: float = 0.02,
                                             maximum_fiber_misalignment: float = 20,
                                             fiber_misalignment_step_size: float = 0.1) -> dict:
    """
    Estimate the tangent kink band width from a measured fiber orientation profile.

    Profile-based counterpart of :func:`estimate_tangent_kink_width`. The
    misalignment probability weights come from the histogram of the measured
    angles (instead of an assumed Gaussian distribution); everything else —
    the constitutive model, the ε-space superposition, the expected tangent
    modulus E[G_tan] and the tangent (kink-onset) condition — is identical.

    Args:
        orientation_profile: Array of measured fiber misalignment angles (degrees).
        material_params: Material properties (must include Vf and fiber_diameter).
        maximum_shear_stress: Upper bound for shear stress discretization (MPa).
        shear_stress_step_size: Resolution for shear stress discretization (MPa).
        maximum_axial_strain: Maximum compressive strain for analysis.
        maximum_fiber_misalignment: Upper bound for misalignment range (degrees).
        fiber_misalignment_step_size: Angular resolution (degrees).

    Returns:
        dict with the same keys as :func:`estimate_tangent_kink_width`.

    Raises:
        ValueError: If Vf/fiber_diameter are missing, the profile range is too
            small (< 99.9% probability mass), or σ_x never exceeds E[G_tan].
    """
    if material_params.Vf is None or material_params.fiber_diameter is None:
        raise ValueError("MaterialParams must include Vf and fiber_diameter for kink band analysis.")

    logger.info(f"Estimating tangent kink width from profile: shape={orientation_profile.shape}")

    E1 = material_params.longitudinal_modulus
    E2 = material_params.transverse_modulus
    nu = material_params.poisson_ratio
    G = material_params.shear_modulus
    tau_y = material_params.tau_y
    K = material_params.K
    n = material_params.n
    Vf = material_params.Vf
    fiber_diameter = material_params.fiber_diameter

    # Derived parameters
    tm = fiber_diameter * (np.sqrt(np.pi / (2 * np.sqrt(3) * Vf)) - 1)
    Vf_2D = fiber_diameter / (fiber_diameter + tm)
    Ef = E1 / Vf
    coefficient = (np.pi ** 2 * Vf_2D * Ef) / 12

    shear_stress_array = np.linspace(0, maximum_shear_stress, int(maximum_shear_stress/shear_stress_step_size)+1)
    shear_strain_array = _shear_strain(shear_stress_array, G, K, tau_y, n)
    misalignment_array = np.linspace(0, maximum_fiber_misalignment, int(maximum_fiber_misalignment/fiber_misalignment_step_size)+1)

    secant_shear_modulus_array = _secant_shear_modulus(shear_stress_array, shear_strain_array, G)

    axial_stress_matrix = np.ndarray((misalignment_array.size, shear_stress_array.size))
    axial_compliance_matrix = np.ndarray((misalignment_array.size, shear_stress_array.size))
    for i, theta in enumerate(misalignment_array):
        theta_rad = np.deg2rad(theta)
        axial_stress_matrix[i, ...] = _axial_stress(shear_stress_array, theta_rad, shear_strain_array)
        axial_compliance_matrix[i, ...] = _axial_compliance(theta_rad, shear_strain_array, secant_shear_modulus_array, E1, E2, nu)

    np.nan_to_num(axial_stress_matrix[0, :], copy=False)
    axial_stress_matrix[0, 0] = np.max(axial_stress_matrix[0, :])
    axial_strain_matrix = axial_stress_matrix*axial_compliance_matrix

    tangent_shear_modulus_array = _tangent_shear_modulus(shear_stress_array, G, K, tau_y, n)
    g_tan_matrix = np.tile(tangent_shear_modulus_array, (misalignment_array.size, 1))

    # ε-space interpolation (zero misalignment)
    maximum_axial_stress_value = np.max(axial_stress_matrix[0, :])
    maximum_axial_strain_value = axial_strain_matrix[0, np.argmax(axial_stress_matrix[0, :])]
    interpolation_function = interp1d(np.array([0, maximum_axial_strain_value]), np.array([0, maximum_axial_stress_value]), kind='linear', bounds_error=False, fill_value="extrapolate")
    g_tan_interp_function = interp1d(np.array([0, maximum_axial_strain_value]), np.array([G, g_tan_matrix[0, np.argmax(axial_stress_matrix[0, :])]]), kind='linear', bounds_error=False, fill_value="extrapolate")
    constant_interval_strain_array = np.linspace(0, maximum_axial_strain, shear_stress_array.size)
    constant_interval_stress_array = interpolation_function(constant_interval_strain_array)
    axial_strain_matrix[0, :] = constant_interval_strain_array
    axial_stress_matrix[0, :] = constant_interval_stress_array
    g_tan_matrix[0, :] = g_tan_interp_function(constant_interval_strain_array)

    # ε-space interpolation (non-zero misalignment)
    for i in range(1, len(misalignment_array)):
        maximum_argment = argrelmax(axial_strain_matrix[i, :])[0]
        minimum_argment = argrelmin(axial_strain_matrix[i, :])[0]
        if len(maximum_argment) == 0:
            interpolation_function = interp1d(axial_strain_matrix[i, :], axial_stress_matrix[i, :], kind='linear', bounds_error=False, fill_value="extrapolate")
            g_tan_interp_function = interp1d(axial_strain_matrix[i, :], g_tan_matrix[i, :], kind='linear', bounds_error=False, fill_value="extrapolate")
            constant_interval_strain_array = np.linspace(0, maximum_axial_strain, shear_stress_array.size)
            constant_interval_stress_array = interpolation_function(constant_interval_strain_array)
            axial_strain_matrix[i, :] = constant_interval_strain_array
            axial_stress_matrix[i, :] = constant_interval_stress_array
            g_tan_matrix[i, :] = g_tan_interp_function(constant_interval_strain_array)
        else:
            interpolation_function_left = interp1d(axial_strain_matrix[i, :maximum_argment[0]], axial_stress_matrix[i, :maximum_argment[0]], kind='linear', bounds_error=False, fill_value="extrapolate")
            interpolation_function_right = interp1d(axial_strain_matrix[i, minimum_argment[0]:], axial_stress_matrix[i, minimum_argment[0]:], kind='linear', bounds_error=False, fill_value="extrapolate")
            g_tan_interp_left = interp1d(axial_strain_matrix[i, :maximum_argment[0]], g_tan_matrix[i, :maximum_argment[0]], kind='linear', bounds_error=False, fill_value="extrapolate")
            g_tan_interp_right = interp1d(axial_strain_matrix[i, minimum_argment[0]:], g_tan_matrix[i, minimum_argment[0]:], kind='linear', bounds_error=False, fill_value="extrapolate")
            constant_interval_strain_array = np.linspace(0, maximum_axial_strain, shear_stress_array.size)
            constant_interval_g_tan_array = np.zeros_like(constant_interval_strain_array)
            for j, value in enumerate(constant_interval_strain_array):
                if value <= axial_strain_matrix[i, maximum_argment[0]]:
                    constant_interval_stress_array[j] = interpolation_function_left(value)
                    constant_interval_g_tan_array[j] = g_tan_interp_left(value)
                else:
                    constant_interval_stress_array[j] = interpolation_function_right(value)
                    constant_interval_g_tan_array[j] = g_tan_interp_right(value)
            axial_strain_matrix[i, :] = constant_interval_strain_array
            axial_stress_matrix[i, :] = constant_interval_stress_array
            g_tan_matrix[i, :] = constant_interval_g_tan_array

    # Probability distribution of fiber misalignment from measured data (histogram)
    flatten_orientation_profile = orientation_profile.ravel()
    probability, _ = np.histogram(flatten_orientation_profile,
                                  bins=int(maximum_fiber_misalignment/fiber_misalignment_step_size),
                                  density=True, range=(0, maximum_fiber_misalignment))
    probability = probability * fiber_misalignment_step_size
    total_probability = np.sum(probability)
    if total_probability < 0.999:
        raise ValueError(f"The range of fiber misalignment is too small. Total probability is {total_probability} less than 1.0.\nConsider using another profile.")

    # Superposition (ε-space) using measured probability weights
    superposition_axial_stress_array = np.zeros(axial_stress_matrix.shape[1])
    compliance_sum = np.zeros(axial_stress_matrix.shape[1])
    for i in range(1, len(misalignment_array)):
        superposition_axial_stress_array += axial_stress_matrix[i, :] * probability[i-1]
        compliance_sum += probability[i-1] / g_tan_matrix[i, :]
    axial_strain_array = np.linspace(0, maximum_axial_strain, shear_stress_array.size)

    # Expected G_tan in ε-space (probability-weighted harmonic mean)
    expected_g_tan_array = 1.0 / compliance_sum

    compression_strength = np.max(superposition_axial_stress_array)
    ultimate_strain = axial_strain_array[np.argmax(superposition_axial_stress_array)]
    logger.info(f"Compression strength (profile): σ_c={compression_strength:.2f} MPa, ε_ult={ultimate_strain:.4f}")

    # Tangent kink width: max(σ_x - E[G_tan]) determines the tangent condition
    diff_array = superposition_axial_stress_array - expected_g_tan_array
    tangent_index = np.argmax(diff_array)
    max_diff = diff_array[tangent_index]
    if max_diff <= 0:
        raise ValueError("σ_x never exceeds E[G_tan] — no valid kink width.")

    tangent_kink_width = fiber_diameter * np.sqrt(coefficient / max_diff)
    tangent_strain = axial_strain_array[tangent_index]
    tangent_stress = superposition_axial_stress_array[tangent_index]
    critical_stress_array = expected_g_tan_array + coefficient * (fiber_diameter / tangent_kink_width) ** 2

    logger.info(f"Tangent kink width (profile): w={tangent_kink_width:.6f}, "
                f"tangent at ε_x={tangent_strain:.6f}, σ_x={tangent_stress:.2f} MPa")

    return {
        "tangent_kink_width": tangent_kink_width,
        "tangent_strain": tangent_strain,
        "tangent_stress": tangent_stress,
        "compression_strength": compression_strength,
        "ultimate_strain": ultimate_strain,
        "axial_stress_array": superposition_axial_stress_array,
        "axial_strain_array": axial_strain_array,
        "expected_g_tan_array": expected_g_tan_array,
        "critical_stress_array": critical_stress_array,
    }
