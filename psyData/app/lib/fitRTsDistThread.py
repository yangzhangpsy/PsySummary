import numpy as np
import pandas as pd
from app.lib.fitProcess import IsolatedFitThread

from app.rtDist import gamma_estimate_x, shifted_gamma_estimate_x, ex_wald_estimate_x, \
    wald_estimate_x, log_normal_estimate_x, shifted_log_normal_estimate_x, weibull_estimate_x, \
    shifted_weibull_estimate_x, ex_gaussian_estimate_x, inverse_gaussian_estimate_x, \
    shifted_inverse_gaussian_estimate_x, shift_wald_estimate_x, FIT_DIAGNOSTIC_NAMES, fit_rt_distribution
from app.fitCancellation import FitCancelled, raise_if_fit_cancelled
from app.diagnosticCurveCache import DiagnosticCurveCache, prepare_record_curves


class FitRTsDistThread(IsolatedFitThread):

    # Mapping of distribution names to their configurations
    # Structure: {Display Name: (Internal Name, Parameter Names, Estimation Function)}
    DISTRIBUTION_MAP = {
        'Gamma (k, θ)': (['shape (k)', 'scale (θ)'], gamma_estimate_x),
        'Shifted Gamma (k, θ, shift)': (['shape (k)', 'scale (θ)', 'shift'], shifted_gamma_estimate_x),
        'Wald (m, a)': (['mean rate (m)', 'response threshold (a)'], wald_estimate_x),
        'Ex-Wald (m, a, τ)': (['mean rate (m)', 'response threshold (a)', 'τ'], ex_wald_estimate_x),
        'Shifted Wald (m, a, shift)': (['mean rate (m)', 'response threshold (a)', 'shift'], shift_wald_estimate_x),
        'Ex-Gaussian (μ, σ, τ)': (['mu (μ)', 'sigma (σ)', 'tau (τ)'], ex_gaussian_estimate_x),
        'Inv-Gaussian (μ, λ)': (['mu (μ)', 'lambda (λ)'], inverse_gaussian_estimate_x),
        'Shifted Inv-Gaussian (μ, λ, shift)': (['mu (μ)', 'lambda (λ)', 'shift'], shifted_inverse_gaussian_estimate_x),
        'Weibull (k, θ)': (['shape (k)', 'scale (θ)'], weibull_estimate_x),
        'Shifted Weibull (k, θ, shift)': (['shape (k)', 'scale (θ)', 'shift'], shifted_weibull_estimate_x),
        'LogNormal (k, θ)': (['shape (k)', 'scale (θ)'], log_normal_estimate_x),
        'Shifted LogNormal (k, θ, shift)': (
            ['shape (k)', 'scale (θ)', 'shift'], shifted_log_normal_estimate_x)
    }

    def __init__(self, dataFrame, operation, row_vars, col_vars, independentVarName, distribution, parent=None,
                 curve_cache=None):
        """
        Initialize the fitting thread with necessary parameters.

        Args:
            dataFrame (pd.DataFrame): Input data for distribution fitting
            operation (str): Type of operation being performed
            row_vars (list): Row grouping variables
            col_vars (list): Column grouping variables
            independentVarName (str): Name of the independent variable
            distribution (str): Distribution to fit
            parent (QObject, optional): Parent QObject
        """
        super().__init__(parent)
        self.dataFrame = dataFrame
        self.operation = operation
        self.row_vars = row_vars
        self.col_vars = col_vars
        self.independentVarName = independentVarName
        self.distribution = distribution
        self.curve_cache = curve_cache if curve_cache is not None else DiagnosticCurveCache()

    def _process_job(self):
        """Transfer only grouping columns and the current target, never the whole source table."""
        columns = list(dict.fromkeys(self.row_vars + self.col_vars + [self.independentVarName]))
        return {'kind': 'distribution', 'frame': self.dataFrame.loc[:, columns],
                'arguments': {'operation': self.operation, 'row_vars': self.row_vars,
                              'col_vars': self.col_vars, 'independentVarName': self.independentVarName,
                              'distribution': self.distribution}}

    def _run_local(self):
        """
        Main thread execution method.
        Handles distribution fitting and error management.
        """
        try:
            # Process the distribution fitting
            self._process_distribution()

        except FitCancelled:
            self.cancelled.emit()
        except Exception as e:
            # Emit error status if fitting fails
            self.fitStatus.emit(2, f'Fitting error: {str(e)}', True)
            self.resultReady.emit(None, [], self.row_vars, self.col_vars, [])

    def _process_distribution(self):
        """
        Core method for processing distribution fitting.

        Returns:
            pd.Series: Fitted distribution results

        Workflow:
        1. Validate distribution
        2. Prepare grouping variables
        3. Perform estimation
        4. Generate parameter names
        5. Emit results
        """
        cancel_check = self.isInterruptionRequested
        raise_if_fit_cancelled(cancel_check)

        # Emit start status
        # self.fitStatus.emit(0, f'Start to fit the distribution via {self.distribution}...', False)

        # Validate and retrieve distribution configuration
        dist_key = self.distribution
        if dist_key not in self.DISTRIBUTION_MAP:
            self.fitStatus.emit(2, f'Invalid distribution parameter: {dist_key}.', True)
            self.resultReady.emit(None, [], self.row_vars, self.col_vars, [])
            return

        # Unpack distribution details
        parameter_names, _estimate_func = self.DISTRIBUTION_MAP[dist_key]

        # Special handling for Wald-family models (reference note only; the queue logs progress).
        if 'Wald' in dist_key:
            self.fitStatus.emit(0, f'See detailed info in Heathcote, (2004), <i>Behavior Research Methods, Instruments & Computers</i>, 36(4): 678-694 ...', False)

        prepared_frame = self._prepare_fit_dataframe()

        # Prepare grouping variables
        group_vars = self.row_vars + self.col_vars

        # Perform estimation (with or without grouping)
        fit_records = []
        groups = prepared_frame.groupby(group_vars, observed=True) if group_vars else None
        total_groups = groups.ngroups if groups is not None else 1
        current_group = 0

        def fit_group(series):
            nonlocal current_group
            raise_if_fit_cancelled(cancel_check)
            current_group += 1
            self.conditionProgress.emit(current_group, total_groups)
            fit = fit_rt_distribution(
                series, dist_key, cancel_check=cancel_check)
            raise_if_fit_cancelled(cancel_check)
            group_value = series.name
            if not isinstance(group_value, tuple):
                group_value = (group_value,)
            fit['group_values'] = group_value if group_vars else ()
            fit['group_vars'] = list(group_vars)
            fit['result_prefix'] = f'{self.independentVarName}@{self.operation}'
            self.curvePreparationProgress.emit(current_group, total_groups)
            try:
                prepare_record_curves(fit, self.curve_cache, cancel_check,
                                      lambda text: self.fitStatus.emit(0, 'Warning: ' + text, False))
            except InterruptedError as error:
                raise FitCancelled(str(error)) from error
            raise_if_fit_cancelled(cancel_check)
            fit_records.append(fit)
            diagnostics = [
                fit['n_valid'],
                'Yes' if fit['converged'] else 'No',
                fit['parameter_boundary'],
                fit['shift_warning'],
                fit['log_likelihood'],
                fit['aic'],
                fit['bic'],
            ]
            group_label = 'Overall' if not group_vars else ', '.join(
                f'{name}={value}' for name, value in zip(group_vars, group_value))
            self.fitStatus.emit(
                0,
                f"Fit diagnostics [{group_label}]: Converged={'Yes' if fit['converged'] else 'No'}; "
                f"N valid={fit['n_valid']}; Parameter boundary={fit['parameter_boundary']}"
                f"{' (' + fit['boundary_details'] + ')' if fit['parameter_boundary'] != 'No' else ''}; "
                f"Shift warning={fit['shift_warning']}"
                f"{' (' + fit['shift_warning_details'] + ')' if fit['shift_warning'] != 'No' else ''}; "
                f"optimizer={fit['message']}",
                False,
            )
            return np.asarray(list(fit['parameters']) + diagnostics, dtype=object)

        if group_vars:
            # Grouped estimation
            grouped_result = groups[self.independentVarName].apply(fit_group)
        else:
            # Single estimation
            grouped_result = pd.Series({'result': fit_group(prepared_frame[self.independentVarName])})

        if grouped_result.empty:
            raise ValueError('No fit results were generated for the current filters.')

        # Generate fully qualified parameter names
        output_names = parameter_names + FIT_DIAGNOSTIC_NAMES
        full_parameter_names = [f"{self.independentVarName}@{self.operation} {item}" for item in output_names]

        # Emit final results
        raise_if_fit_cancelled(cancel_check)
        self.resultReady.emit(grouped_result, full_parameter_names, self.row_vars, self.col_vars, fit_records)

    def _prepare_fit_dataframe(self):
        required_columns = []
        for column_name in self.row_vars + self.col_vars + [self.independentVarName]:
            if column_name not in required_columns:
                required_columns.append(column_name)

        target_values = pd.to_numeric(self.dataFrame[self.independentVarName], errors='coerce')
        valid_mask = target_values.notna() & np.isfinite(target_values)

        # Retain groups with zero valid RTs so they report N=0/Converged=No.
        prepared_frame = self.dataFrame.loc[:, required_columns].copy()
        prepared_frame[self.independentVarName] = target_values.where(valid_mask).to_numpy()

        if not valid_mask.any():
            raise ValueError(
                f"No valid numeric data remain in '{self.independentVarName}' after filtering.")

        return prepared_frame
