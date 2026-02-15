"""
Numerical Analysis Error Solver
Handles various types of mathematical errors in numerical computations
"""

import math
from typing import Union, Tuple, List


class NumericalErrorSolver:
    """Class to solve and analyze numerical errors in mathematical computations"""
    
    @staticmethod
    def absolute_error(true_value: float, approximate_value: float) -> float:
        """
        Calculate absolute error
        Ea = |true_value - approximate_value|
        """
        return abs(true_value - approximate_value)
    
    @staticmethod
    def relative_error(true_value: float, approximate_value: float) -> float:
        """
        Calculate relative error (in decimal form)
        Er = |true_value - approximate_value| / |true_value|
        """
        if true_value == 0:
            raise ValueError("True value cannot be zero for relative error calculation")
        return abs(true_value - approximate_value) / abs(true_value)
    
    @staticmethod
    def percent_error(true_value: float, approximate_value: float) -> float:
        """
        Calculate percent error
        Percent Error = Relative Error × 100%
        """
        return NumericalErrorSolver.relative_error(true_value, approximate_value) * 100
    
    @staticmethod
    def error_propagation(f, values: List[float], deltas: List[float]) -> float:
        """
        Calculate error propagation for a function f(x1, x2, ...)
        Uses partial derivatives approximation
        
        Args:
            f: Function that takes values as arguments
            values: List of function parameter values
            deltas: List of error magnitudes for each parameter
        
        Returns:
            Estimated error in f
        """
        total_error = 0
        h = 1e-6  # Small step for numerical derivative
        
        for i in range(len(values)):
            # Compute partial derivative ∂f/∂xi
            values_plus = values.copy()
            values_plus[i] += h
            
            values_minus = values.copy()
            values_minus[i] -= h
            
            partial_derivative = (f(*values_plus) - f(*values_minus)) / (2 * h)
            
            # Contribution to error
            total_error += (partial_derivative * deltas[i]) ** 2
        
        return math.sqrt(total_error)
    
    @staticmethod
    def taylor_truncation_error(
        derivative_at_point: float,
        next_derivative: float,
        step_size: float,
        order: int
    ) -> float:
        """
        Calculate truncation error for Taylor series approximation
        Error ≈ (f^(n+1)(ξ) / (n+1)!) * h^(n+1)
        
        Args:
            derivative_at_point: Value of the (n+1)th derivative
            next_derivative: Estimate of next derivative
            step_size: h (step size)
            order: n (order of Taylor expansion)
        
        Returns:
            Estimated truncation error
        """
        factorial = math.factorial(order + 1)
        error = abs(derivative_at_point / factorial) * (step_size ** (order + 1))
        return error
    
    @staticmethod
    def rounding_error_accumulation(
        initial_error: float,
        num_operations: int,
        operation_type: str = "addition"
    ) -> float:
        """
        Estimate accumulated rounding error
        
        Args:
            initial_error: Machine epsilon or initial rounding error
            num_operations: Number of operations performed
            operation_type: "addition", "multiplication", or "division"
        
        Returns:
            Estimated accumulated error
        """
        if operation_type == "addition":
            return initial_error * num_operations
        elif operation_type == "multiplication":
            return initial_error * num_operations
        elif operation_type == "division":
            return initial_error * num_operations * 2
        else:
            raise ValueError(f"Unknown operation type: {operation_type}")
    
    @staticmethod
    def machine_epsilon() -> float:
        """Calculate machine epsilon (smallest float where 1 + epsilon != 1)"""
        epsilon = 1.0
        while 1.0 + epsilon != 1.0:
            epsilon /= 2.0
        return epsilon * 2
    
    @staticmethod
    def convergence_rate(
        errors: List[float],
        step_sizes: List[float]
    ) -> float:
        """
        Calculate convergence rate (order of convergence)
        Using: error ≈ C * h^p, find p
        
        Args:
            errors: List of errors at different step sizes
            step_sizes: Corresponding list of step sizes
        
        Returns:
            Convergence order (p)
        """
        if len(errors) < 2 or len(step_sizes) < 2:
            raise ValueError("Need at least 2 data points")
        
        # Using log transformation: log(error) = log(C) + p*log(h)
        log_errors = [math.log(abs(e)) for e in errors if e != 0]
        log_steps = [math.log(abs(h)) for h in step_sizes if h != 0]
        
        if len(log_errors) < 2:
            raise ValueError("Not enough non-zero errors")
        
        # Calculate slope (convergence order)
        n = len(log_errors)
        sum_xy = sum(log_steps[i] * log_errors[i] for i in range(n))
        sum_x = sum(log_steps)
        sum_y = sum(log_errors)
        sum_x2 = sum(x**2 for x in log_steps)
        
        denominator = n * sum_x2 - sum_x**2
        if denominator == 0:
            return 0
        
        p = (n * sum_xy - sum_x * sum_y) / denominator
        return p
    
    @staticmethod
    def condition_number(
        func,
        x: float,
        h: float = 1e-5
    ) -> float:
        """
        Calculate condition number: κ = |x * f'(x) / f(x)|
        Measures sensitivity of function to input changes
        
        Args:
            func: Function to analyze
            x: Point at which to calculate condition number
            h: Step size for numerical derivative
        
        Returns:
            Condition number (κ)
        """
        f_x = func(x)
        if f_x == 0:
            raise ValueError("Function value cannot be zero")
        
        # Numerical derivative
        f_derivative = (func(x + h) - func(x - h)) / (2 * h)
        
        condition_num = abs((x * f_derivative) / f_x)
        return condition_num
    
    @staticmethod
    def error_bounds_bisection(
        a: float,
        b: float,
        tolerance: float
    ) -> int:
        """
        Calculate number of iterations needed for bisection method
        to achieve desired accuracy
        
        Returns:
            Number of iterations required
        """
        if tolerance <= 0:
            raise ValueError("Tolerance must be positive")
        
        iterations = math.ceil(math.log2((b - a) / tolerance))
        return iterations
    
    @staticmethod
    def stability_analysis(
        condition_number: float,
        relative_input_error: float
    ) -> float:
        """
        Estimate relative output error based on stability
        Relative Output Error ≈ κ × Relative Input Error
        
        Args:
            condition_number: κ (condition number of problem)
            relative_input_error: Relative input error
        
        Returns:
            Estimated relative output error
        """
        return condition_number * relative_input_error
    
    @staticmethod
    def richardson_extrapolation(
        f1: float,
        f2: float,
        ratio: float = 2
    ) -> Tuple[float, float]:
        """
        Use Richardson extrapolation to improve accuracy
        f_improved = (ratio^p * f2 - f1) / (ratio^p - 1)
        
        Args:
            f1: Result with step size h
            f2: Result with step size h/ratio
            ratio: Ratio of step sizes (default: 2)
        
        Returns:
            Tuple of (improved estimate, error estimate)
        """
        p = 2  # Default order of convergence
        f_improved = (ratio**p * f2 - f1) / (ratio**p - 1)
        error = abs(f_improved - f2)
        return f_improved, error


class ErrorAnalysisTools:
    """Additional tools for error analysis"""
    
    @staticmethod
    def forward_error_analysis(
        true_value: float,
        computed_value: float,
        relative_error_bound: float
    ) -> dict:
        """
        Perform forward error analysis
        
        Returns:
            Dictionary with error metrics
        """
        abs_error = NumericalErrorSolver.absolute_error(true_value, computed_value)
        rel_error = NumericalErrorSolver.relative_error(true_value, computed_value)
        pct_error = NumericalErrorSolver.percent_error(true_value, computed_value)
        
        return {
            "absolute_error": abs_error,
            "relative_error": rel_error,
            "percent_error": pct_error,
            "within_bound": rel_error <= relative_error_bound
        }
    
    @staticmethod
    def backward_error_analysis(
        exact_function,
        approximate_function,
        input_value: float
    ) -> float:
        """
        Estimate the backward error (change in input that explains the output error)
        """
        f_exact = exact_function(input_value)
        f_approx = approximate_function(input_value)
        output_error = abs(f_exact - f_approx)
        
        # Numerical derivative to estimate required input change
        h = 1e-6
        derivative = (exact_function(input_value + h) - exact_function(input_value - h)) / (2 * h)
        
        if derivative == 0:
            return float('inf')
        
        backward_error = output_error / abs(derivative)
        return backward_error
    
    @staticmethod
    def error_summary(
        true_value: float,
        approximate_value: float,
        step_size: float = None
    ) -> str:
        """
        Generate a summary report of all errors
        """
        summary = f"""
        ===== ERROR ANALYSIS SUMMARY =====
        True Value:          {true_value}
        Approximate Value:   {approximate_value}
        Absolute Error:      {NumericalErrorSolver.absolute_error(true_value, approximate_value):.2e}
        Relative Error:      {NumericalErrorSolver.relative_error(true_value, approximate_value):.2e}
        Percent Error:       {NumericalErrorSolver.percent_error(true_value, approximate_value):.4f}%
        Machine Epsilon:     {NumericalErrorSolver.machine_epsilon():.2e}
        """
        if step_size:
            summary += f"        Step Size:           {step_size}\n"
        summary += "        ====================================="
        return summary


# Example usage
if __name__ == "__main__":
    solver = NumericalErrorSolver()
    
    # Example 1: Basic error calculation
    print("Example 1: Error Calculations")
    true_val = math.pi
    approx_val = 3.14159
    
    print(f"True value: {true_val}")
    print(f"Approximate value: {approx_val}")
    print(f"Absolute error: {solver.absolute_error(true_val, approx_val):.2e}")
    print(f"Relative error: {solver.relative_error(true_val, approx_val):.2e}")
    print(f"Percent error: {solver.percent_error(true_val, approx_val):.4f}%")
    
    # Example 2: Machine epsilon
    print(f"\nExample 2: Machine Epsilon")
    print(f"Machine epsilon: {solver.machine_epsilon():.2e}")
    
    # Example 3: Error summary
    print(f"\nExample 3: Error Summary")
    tools = ErrorAnalysisTools()
    print(tools.error_summary(true_val, approx_val))
