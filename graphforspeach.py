import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Circle, Wedge
import pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class AudioPsychologyVisualizerDetailed:
    """
    Enhanced visualization system for audio psychology analysis results with detailed graphs.
    Creates professional-grade charts with improved aesthetics and deeper insights.
    """
    
    def __init__(self):
        # Set modern styling
        plt.style.use('default')
        sns.set_palette("husl")
        
        self.colors = {
            'emotion': '#FF6B6B',      # Red
            'deception': '#FF8E53',    # Orange  
            'confidence': '#4ECDC4',   # Teal
            'engagement': '#45B7D1',   # Blue
            'sentiment': '#96CEB4',    # Green
            'filler': '#FECA57',       # Yellow
            'stress': '#FF9FF3',       # Pink
            'clarity': '#A8E6CF',      # Light green
            'primary': '#2C3E50',      # Dark blue
            'secondary': '#34495E'     # Dark gray
        }
        
        # Enhanced color palettes
        self.gradients = {
            'confidence': ['#E8F8F5', '#A3E4D7', '#52C9B0', '#4ECDC4', '#45B7B8'],
            'risk': ['#D5F4E6', '#FDEAA7', '#FDCB6E', '#E17055', '#D63031'],
            'emotion': ['#FFE8E8', '#FFB3B3', '#FF8080', '#FF6B6B', '#E74C3C']
        }
    
    def create_radar_chart(self, results, title="Detailed Audio Psychology Profile", save_path=None):
        """Create enhanced radar/spider chart with professional styling"""
        
        metrics = self._extract_normalized_metrics(results)
        if not metrics:
            print("No metrics available for radar chart")
            return None
            
        labels = list(metrics.keys())
        values = list(metrics.values())
        
        # Setup radar chart
        num_vars = len(labels)
        angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
        values += values[:1]
        angles += angles[:1]
        
        fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(polar=True))
        fig.patch.set_facecolor('white')
        
        # Plot main line with enhanced styling
        ax.plot(angles, values, color=self.colors['confidence'], linewidth=3, 
                marker='o', markersize=10, markerfacecolor='white', 
                markeredgecolor=self.colors['confidence'], markeredgewidth=1,
                label='Current Analysis')
        
        # Fill area with gradient effect
        ax.fill(angles, values, color=self.colors['confidence'], alpha=0.25)
        
        # Customize axes
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, fontsize=14, fontweight='bold', color=self.colors['primary'])
        ax.set_ylim(0, 1)
        
        # Enhanced grid
        ax.set_yticks(np.arange(0.2, 1.1, 0.2))
        ax.set_yticklabels([f'{i:.1f}' for i in np.arange(0.2, 1.1, 0.2)], 
                          fontsize=12, color=self.colors['secondary'])
        ax.grid(True, color='gray', linestyle='--', linewidth=1, alpha=0.7)
        
        # Add value annotations with enhanced styling
        for angle, value, label in zip(angles[:-1], values[:-1], labels):
            # Background circle for value
            circle = Circle((angle, value), 0.08, transform=ax.transData, 
                          facecolor='white', edgecolor=self.colors['confidence'], 
                          linewidth=1, zorder=10)
            ax.add_patch(circle)
            
            # Value text
            ax.text(angle, value, f'{value:.2f}', ha='center', va='center', 
                   fontsize=10, fontweight='bold', color=self.colors['primary'], zorder=11)
        
        # Enhanced title
        plt.title(title, fontsize=18, fontweight='bold', color=self.colors['primary'], 
                 y=1.08, pad=18)
        
        # Add legend
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        
        plt.show()
        return fig
    
    def create_emotion_wheel(self, emotion_results, save_path=None):
        """Enhanced emotion analysis with 3D-style pie chart and detailed bars"""
        
        if not emotion_results:
            print("No emotion data available")
            return None
            
        emotion_scores = emotion_results.get('emotion_scores', {})
        primary_emotion = emotion_results.get('primary_emotion', 'neutral')
        valence = emotion_results.get('valence', 0)
        arousal = emotion_results.get('arousal', 0.5)
        
        emotions = list(emotion_scores.keys())
        scores = list(emotion_scores.values())
        
        # Create figure with custom layout
        fig = plt.figure(figsize=(19, 9))
        fig.patch.set_facecolor('white')
        
        # Create custom grid
        gs = fig.add_gridspec(2, 4, height_ratios=[3, 1], width_ratios=[3, 1, 1, 1])
        
        # 1. Enhanced emotion wheel
        ax1 = fig.add_subplot(gs[:, 0])
        
        # Custom colors for emotions
        emotion_colors = plt.cm.Set3(np.linspace(0, 1, len(emotions)))
        
        # Create pie with enhanced styling
        wedges, texts, autotexts = ax1.pie(scores, labels=emotions, colors=emotion_colors, 
                                          autopct='%1.1f%%', startangle=90,
                                          textprops={'fontsize': 12, 'fontweight': 'bold'},
                                          pctdistance=0.85, labeldistance=1.1)
        
        # Highlight primary emotion
        if primary_emotion in emotions:
            primary_idx = emotions.index(primary_emotion)
            wedges[primary_idx].set_edgecolor('black')
            wedges[primary_idx].set_linewidth(4)
            
        # Add center circle for donut effect
        centre_circle = Circle((0, 0), 0.60, fc='white', ec='black', linewidth=1)
        ax1.add_artist(centre_circle)
        
        # Center text
        ax1.text(0, 0, f'Primary\n{primary_emotion.upper()}', ha='center', va='center',
                fontsize=12, fontweight='bold', color=self.colors['primary'])
        
        ax1.set_title('Emotion Distribution Analysis', fontsize=14, fontweight='bold', 
                     color=self.colors['primary'], pad=18)
        
        # 2. Enhanced valence analysis
        ax2 = fig.add_subplot(gs[0, 1])
        
        # Create gradient bar for valence
        valence_colors = ['#FF6B6B' if valence < 0 else '#4ECDC4']
        bars = ax2.barh(['Valence'], [abs(valence)], color=valence_colors, alpha=0.8, height=0.54)
        
        # Add background bar
        ax2.barh(['Valence'], [1], color='lightgray', alpha=0.3, height=0.54)
        
        ax2.set_xlim(0, 1)
        ax2.set_xlabel('Magnitude', fontsize=10, fontweight='bold')
        ax2.set_title(f'Valence: {valence:.2f}\n{"Negative" if valence < 0 else "Positive"}', 
                     fontsize=12, fontweight='bold', color=self.colors['primary'])
        
        # Add value annotation
        ax2.text(abs(valence) + 0.05, 0, f'{valence:.2f}', va='center', 
                fontsize=10, fontweight='bold')
        
        # 3. Enhanced arousal analysis
        ax3 = fig.add_subplot(gs[0, 2])
        
        arousal_color = plt.cm.Reds(arousal)
        bars = ax3.barh(['Arousal'], [arousal], color=arousal_color, alpha=0.8, height=0.54)
        ax3.barh(['Arousal'], [1], color='lightgray', alpha=0.3, height=0.54)
        
        ax3.set_xlim(0, 1)
        ax3.set_xlabel('Level', fontsize=10, fontweight='bold')
        ax3.set_title(f'Arousal: {arousal:.2f}\n{"High" if arousal > 0.6 else "Medium" if arousal > 0.3 else "Low"}', 
                     fontsize=12, fontweight='bold', color=self.colors['primary'])
        
        ax3.text(arousal + 0.05, 0, f'{arousal:.2f}', va='center', 
                fontsize=10, fontweight='bold')
        
        # 4. Emotion confidence meter
        ax4 = fig.add_subplot(gs[0, 3])
        confidence = emotion_results.get('confidence', 0.5)
        
        self._create_enhanced_gauge(ax4, confidence, "Confidence", self.colors['confidence'])
        
        # 5. Detailed emotion breakdown table
        ax5 = fig.add_subplot(gs[1, :])
        ax5.axis('off')
        
        # Create emotion breakdown table
        emotion_df = pd.DataFrame({
            'Emotion': emotions,
            'Score': [f'{score:.3f}' for score in scores],
            'Percentage': [f'{score*100:.1f}%' for score in scores]
        })
        
        table = ax5.table(cellText=emotion_df.values, colLabels=emotion_df.columns,
                         cellLoc='center', loc='center', bbox=[0.1, 0.2, 0.8, 0.6])
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 2)
        
        # Style the table
        for i in range(len(emotion_df.columns)):
            table[(0, i)].set_facecolor(self.colors['confidence'])
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        ax5.set_title('Detailed Emotion Scores', fontsize=12, fontweight='bold', 
                     color=self.colors['primary'], y=0.9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        
        plt.show()
        return fig
    
    def create_confidence_dashboard(self, confidence_results, save_path=None):
        """Enhanced confidence dashboard with professional styling and detailed metrics"""
        
        if not confidence_results:
            print("No confidence data available")
            return None
            
        overall_score = confidence_results.get('overall_confidence_score', 0.5)
        components = confidence_results.get('confidence_components', {})
        confidence_level = confidence_results.get('confidence_level', 'unknown')
        interpretation = confidence_results.get('interpretation', 'No interpretation available')
        
        fig, axs = plt.subplots(2, 3, figsize=(18, 12))
        fig.patch.set_facecolor('white')
        
        # 1. Enhanced overall confidence gauge
        self._create_enhanced_gauge(axs[0, 0], overall_score, "Overall Confidence", 
                                  self.colors['confidence'])
        
        # 2. Detailed component analysis
        if components:
            comp_names = [name.replace('_', ' ').title() for name in components.keys()]
            comp_values = list(components.values())
            
            # Create horizontal bar chart with gradient
            colors = [plt.cm.viridis(val) for val in comp_values]
            bars = axs[0, 1].barh(comp_names, comp_values, color=colors, alpha=0.8, height=0.54)
            
            # Add value labels
            for i, (bar, value) in enumerate(zip(bars, comp_values)):
                axs[0, 1].text(value + 0.02, bar.get_y() + bar.get_height()/2, 
                              f'{value:.3f}', va='center', fontsize=9, fontweight='bold')
            
            axs[0, 1].set_xlim(0, max(comp_values) * 1.2)
            axs[0, 1].set_xlabel('Confidence Score', fontsize=10, fontweight='bold')
            axs[0, 1].set_title('Component Breakdown', fontsize=12, fontweight='bold', 
                               color=self.colors['primary'])
            axs[0, 1].grid(True, axis='x', alpha=0.3)
        
        # 3. Confidence level classification
        levels = ['Very Low', 'Low', 'Moderate', 'High', 'Very High']
        level_values = [0.2, 0.4, 0.6, 0.8, 1.0]
        current_level = confidence_level.replace('_', ' ').title()
        
        # Enhanced bar chart with gradient colors
        gradient_colors = self.gradients['confidence']
        bar_colors = []
        
        for i, level in enumerate(levels):
            if level == current_level:
                bar_colors.append(gradient_colors[i])
            else:
                bar_colors.append('lightgray')
        
        bars = axs[0, 2].bar(levels, level_values, color=bar_colors, alpha=0.8, 
                            edgecolor='black', linewidth=1)
        
        # Highlight current level
        if current_level in levels:
            current_idx = levels.index(current_level)
            bars[current_idx].set_edgecolor('black')
            bars[current_idx].set_linewidth(3)
        
        axs[0, 2].set_ylim(0, 1.1)
        axs[0, 2].set_ylabel('Threshold', fontsize=10, fontweight='bold')
        axs[0, 2].set_title('Confidence Classification', fontsize=12, fontweight='bold',
                           color=self.colors['primary'])
        axs[0, 2].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars, level_values):
            axs[0, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                          f'{value:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # 4. Confidence trend simulation (placeholder)
        ax_trend = axs[1, 0]
        time_points = np.arange(1, 11)
        confidence_trend = np.random.normal(overall_score, 0.1, 10)
        confidence_trend = np.clip(confidence_trend, 0, 1)
        
        ax_trend.plot(time_points, confidence_trend, marker='o', linewidth=1, 
                     markersize=7, color=self.colors['confidence'])
        ax_trend.fill_between(time_points, confidence_trend, alpha=0.3, 
                             color=self.colors['confidence'])
        ax_trend.axhline(y=overall_score, color='red', linestyle='--', linewidth=1, 
                        label=f'Current: {overall_score:.2f}')
        
        ax_trend.set_xlabel('Time Points', fontsize=10, fontweight='bold')
        ax_trend.set_ylabel('Confidence Score', fontsize=10, fontweight='bold')
        ax_trend.set_title('Confidence Trend', fontsize=12, fontweight='bold',
                          color=self.colors['primary'])
        ax_trend.legend()
        ax_trend.grid(True, alpha=0.3)
        ax_trend.set_ylim(0, 1)
        
        # 5. Detailed interpretation panel
        ax_interp = axs[1, 1:]
        for ax in ax_interp.flat:
            ax.axis('off')
        
        # Combine interpretation axes
        ax_combined = fig.add_subplot(2, 3, (5, 6))
        ax_combined.axis('off')
        
        # Create interpretation box with enhanced styling
        interpretation_box = {
            'boxstyle': 'round,pad=1.5',
            'facecolor': self.colors['confidence'],
            'alpha': 0.1,
            'edgecolor': self.colors['confidence'],
            'linewidth': 2
        }
        
        ax_combined.text(0.05, 0.95, 'Confidence Analysis Summary', 
                        fontsize=16, fontweight='bold', color=self.colors['primary'],
                        transform=ax_combined.transAxes)
        
        # Overall score with visual indicator
        score_color = self._get_confidence_color(overall_score)
        ax_combined.text(0.05, 0.85, f'Overall Confidence Score: ', 
                        fontsize=12, fontweight='bold', transform=ax_combined.transAxes)
        ax_combined.text(0.45, 0.85, f'{overall_score:.3f}/1.000', 
                        fontsize=12, fontweight='bold', color=score_color,
                        transform=ax_combined.transAxes)
        
        # Classification
        ax_combined.text(0.05, 0.75, f'Classification: {current_level}', 
                        fontsize=12, fontweight='bold', color=score_color,
                        transform=ax_combined.transAxes)
        
        # Interpretation
        ax_combined.text(0.05, 0.65, 'Interpretation:', 
                        fontsize=12, fontweight='bold', transform=ax_combined.transAxes)
        
        # Wrap interpretation text
        wrapped_interpretation = self._wrap_text(interpretation, 80)
        ax_combined.text(0.05, 0.55, wrapped_interpretation, 
                        fontsize=10, transform=ax_combined.transAxes, 
                        verticalalignment='top', bbox=interpretation_box)
        
        # Key insights
        if components:
            top_component = max(components, key=components.get)
            bottom_component = min(components, key=components.get)
            
            ax_combined.text(0.05, 0.25, 'Key Insights:', 
                            fontsize=12, fontweight='bold', transform=ax_combined.transAxes)
            ax_combined.text(0.05, 0.18, f'• Strongest: {top_component.replace("_", " ").title()} ({components[top_component]:.2f})', 
                            fontsize=10, color='green', transform=ax_combined.transAxes)
            ax_combined.text(0.05, 0.12, f'• Needs improvement: {bottom_component.replace("_", " ").title()} ({components[bottom_component]:.2f})', 
                            fontsize=10, color='orange', transform=ax_combined.transAxes)
        
        plt.suptitle('Comprehensive Confidence Analysis Dashboard', 
                    fontsize=18, fontweight='bold', color=self.colors['primary'], y=0.98)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        
        plt.show()
        return fig
    
    def create_deception_analysis(self, deception_results, save_path=None):
        """Enhanced deception analysis with risk assessment and detailed indicators"""
        
        if not deception_results:
            print("No deception data available")
            return None
            
        deception_prob = deception_results.get('deception_probability', 0.5)
        is_deceptive = deception_results.get('is_deceptive', False)
        indicators = deception_results.get('indicators', [])
        confidence = deception_results.get('confidence', 0.5)
        explanation = deception_results.get('explanation', 'No explanation available')
        
        fig = plt.figure(figsize=(18, 14))
        fig.patch.set_facecolor('white')
        
        # Create custom layout
        gs = fig.add_gridspec(3, 3, height_ratios=[2, 2, 1])
        
        # 1. Enhanced deception probability gauge
        ax1 = fig.add_subplot(gs[0, 0])
        color = self.colors['deception'] if deception_prob > 0.5 else self.colors['confidence']
        self._create_enhanced_gauge(ax1, deception_prob, "Deception Probability", color)
        
        # 2. Risk assessment matrix
        ax2 = fig.add_subplot(gs[0, 1])
        
        risk_levels = ['Very Low\n(0-20%)', 'Low\n(20-40%)', 'Moderate\n(40-60%)', 
                      'High\n(60-80%)', 'Very High\n(80-100%)']
        risk_thresholds = [0.2, 0.4, 0.6, 0.8, 1.0]
        current_risk_idx = min(4, int(deception_prob * 5))
        
        # Enhanced risk visualization
        risk_colors = self.gradients['risk']
        bar_colors = [risk_colors[i] if i == current_risk_idx else 'lightgray' 
                     for i in range(len(risk_levels))]
        
        bars = ax2.bar(range(len(risk_levels)), risk_thresholds, 
                      color=bar_colors, alpha=0.8, edgecolor='black', linewidth=1)
        
        # Highlight current risk
        bars[current_risk_idx].set_edgecolor('red')
        bars[current_risk_idx].set_linewidth(3)
        
        ax2.set_xticks(range(len(risk_levels)))
        ax2.set_xticklabels(risk_levels, fontsize=9, rotation=15)
        ax2.set_ylabel('Risk Threshold', fontsize=10, fontweight='bold')
        ax2.set_title('Deception Risk Assessment', fontsize=12, fontweight='bold',
                     color=self.colors['primary'])
        ax2.set_ylim(0, 1.1)
        
        # Add probability marker
        ax2.axhline(y=deception_prob, color='red', linestyle='--', linewidth=1,
                   label=f'Current: {deception_prob:.1%}')
        ax2.legend()
        
        # 3. Confidence in analysis
        ax3 = fig.add_subplot(gs[0, 2])
        self._create_enhanced_gauge(ax3, confidence, "Analysis Confidence", 
                                  self.colors['engagement'])
        
        # 4. Detailed indicator breakdown
        ax4 = fig.add_subplot(gs[1, :2])
        
        if indicators:
            # Categorize indicators
            indicator_categories = {
                'Pitch & Prosody': [],
                'Voice Quality': [],
                'Speech Fluency': [],
                'Timing & Rate': [],
                'Other': []
            }
            
            for indicator in indicators:
                if any(term in indicator.lower() for term in ['pitch', 'f0', 'prosody', 'intonation']):
                    indicator_categories['Pitch & Prosody'].append(indicator)
                elif any(term in indicator.lower() for term in ['jitter', 'shimmer', 'hnr', 'quality']):
                    indicator_categories['Voice Quality'].append(indicator)
                elif any(term in indicator.lower() for term in ['pause', 'hesitation', 'fluency', 'disfluency']):
                    indicator_categories['Speech Fluency'].append(indicator)
                elif any(term in indicator.lower() for term in ['rate', 'speed', 'timing', 'duration']):
                    indicator_categories['Timing & Rate'].append(indicator)
                else:
                    indicator_categories['Other'].append(indicator)
            
            # Create stacked bar chart
            category_counts = [len(indicators_list) for indicators_list in indicator_categories.values()]
            category_names = list(indicator_categories.keys())
            
            if sum(category_counts) > 0:
                # Create pie chart for indicator categories
                non_zero_counts = [(name, count) for name, count in zip(category_names, category_counts) if count > 0]
                if non_zero_counts:
                    labels, counts = zip(*non_zero_counts)
                    colors = plt.cm.Reds(np.linspace(0.4, 0.9, len(labels)))
                    
                    wedges, texts, autotexts = ax4.pie(counts, labels=labels, autopct='%1.0f',
                                                      colors=colors, startangle=90)
                    ax4.set_title('Deception Indicators by Category', fontsize=12, fontweight='bold',
                                 color=self.colors['primary'])
                    
                    # Style the pie chart
                    for autotext in autotexts:
                        autotext.set_color('white')
                        autotext.set_fontweight('bold')
        else:
            ax4.text(0.5, 0.5, 'No Deception Indicators Detected', 
                    ha='center', va='center', fontsize=14, fontweight='bold',
                    color='green', transform=ax4.transAxes,
                    bbox=dict(boxstyle="round,pad=1.3", facecolor="lightgreen", alpha=0.3))
            ax4.set_title('Deception Indicators Analysis', fontsize=12, fontweight='bold',
                         color=self.colors['primary'])
        
        # 5. Status and summary panel
        ax5 = fig.add_subplot(gs[1, 2])
        ax5.axis('off')
        
        # Status indicator
        status = "DECEPTIVE PATTERNS" if is_deceptive else "TRUTHFUL PATTERNS"
        status_color = '#FF6B6B' if is_deceptive else '#4ECDC4'
        
        # Create status box
        status_box = {
            'boxstyle': 'round,pad=1.5',
            'facecolor': status_color,
            'alpha': 0.2,
            'edgecolor': status_color,
            'linewidth': 3
        }
        
        ax5.text(0.5, 0.9, 'ANALYSIS RESULT', ha='center', va='top', 
                fontsize=12, fontweight='bold', transform=ax5.transAxes)
        
        ax5.text(0.5, 0.75, status, ha='center', va='center', 
                fontsize=14, fontweight='bold', color=status_color,
                transform=ax5.transAxes, bbox=status_box)
        
        # Key metrics
        ax5.text(0.1, 0.55, 'Key Metrics:', fontsize=10, fontweight='bold', 
                transform=ax5.transAxes)
        ax5.text(0.1, 0.45, f'• Probability: {deception_prob:.1%}', fontsize=9, 
                transform=ax5.transAxes)
        ax5.text(0.1, 0.38, f'• Confidence: {confidence:.1%}', fontsize=9, 
                transform=ax5.transAxes)
        ax5.text(0.1, 0.31, f'• Indicators: {len(indicators)}', fontsize=9, 
                transform=ax5.transAxes)
        
        # Risk level
        risk_level = risk_levels[current_risk_idx].split('\n')[0]
        ax5.text(0.1, 0.20, f'• Risk Level: {risk_level}', fontsize=9, 
                color=risk_colors[current_risk_idx], fontweight='bold',
                transform=ax5.transAxes)
        
        # 6. Detailed explanation panel
        ax6 = fig.add_subplot(gs[2, :])
        ax6.axis('off')
        
        # Title
        ax6.text(0.02, 0.85, 'Detailed Analysis Explanation:', 
                fontsize=14, fontweight='bold', color=self.colors['primary'],
                transform=ax6.transAxes)
        
        # Explanation text
        wrapped_explanation = self._wrap_text(explanation, 120)
        ax6.text(0.02, 0.7, wrapped_explanation, fontsize=10, 
                transform=ax6.transAxes, verticalalignment='top')
        
        # Key indicators list
        if indicators:
            ax6.text(0.02, 0.35, 'Detected Indicators:', 
                    fontsize=12, fontweight='bold', color=self.colors['primary'],
                    transform=ax6.transAxes)
            
            for i, indicator in enumerate(indicators[:5]):  # Show top 5
                ax6.text(0.05, 0.25 - i*0.05, f'• {indicator}', 
                        fontsize=9, transform=ax6.transAxes)
        
        plt.suptitle('Comprehensive Deception Analysis Report', 
                    fontsize=18, fontweight='bold', color=self.colors['primary'], y=0.98)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        
        plt.show()
        return fig
    
    def create_speaking_style_analysis(self, style_results, save_path=None):
        """Enhanced speaking style analysis with detailed characteristics and engagement metrics"""
        
        if not style_results:
            print("No speaking style data available")
            return None
            
        primary_style = style_results.get('primary_style', 'unknown')
        characteristics = style_results.get('characteristics', [])
        style_scores = style_results.get('style_scores', {})
        engagement_score = style_results.get('engagement_score', 0.5)
        engagement_level = style_results.get('engagement_level', 'unknown')
        speaking_rate = style_results.get('speaking_rate', 2.0)
        
        fig = plt.figure(figsize=(18, 14))
        fig.patch.set_facecolor('white')
        
        # Create custom layout
        gs = fig.add_gridspec(3, 3, height_ratios=[2, 2, 1])
        
        # 1. Enhanced style characteristics radar
        if style_scores:
            ax1 = fig.add_subplot(gs[0, 0], projection='polar')
            
            labels = [label.replace('_', ' ').title() for label in style_scores.keys()]
            values = list(style_scores.values())
            
            num_vars = len(labels)
            angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
            values += values[:1]
            angles += angles[:1]
            
            # Enhanced radar styling
            ax1.set_theta_zero_location('N')
            ax1.set_theta_direction(-1)
            
            ax1.plot(angles, values, color=self.colors['engagement'], linewidth=2, 
                    marker='o', markersize=9, markerfacecolor='white',
                    markeredgecolor=self.colors['engagement'], markeredgewidth=1)
            ax1.fill(angles, values, color=self.colors['engagement'], alpha=0.25)
            
            ax1.set_xticks(angles[:-1])
            ax1.set_xticklabels(labels, fontsize=10, fontweight='bold')
            ax1.set_ylim(0, 1)
            ax1.set_title('Style Characteristics Profile', fontsize=12, fontweight='bold',
                         color=self.colors['primary'], pad=18)
            
            # Add value annotations
            for angle, value in zip(angles[:-1], values[:-1]):
                ax1.text(angle, value + 0.05, f'{value:.2f}', ha='center', va='center',
                        fontsize=9, fontweight='bold', color=self.colors['primary'])
        
        # 2. Engagement analysis
        ax2 = fig.add_subplot(gs[0, 1])
        self._create_enhanced_gauge(ax2, engagement_score, "Engagement Level", 
                                  self.colors['engagement'])
        
        # 3. Speaking rate analysis with context
        ax3 = fig.add_subplot(gs[0, 2])
        
        rate_categories = ['Very Slow', 'Slow', 'Normal', 'Fast', 'Very Fast']
        rate_ranges = [(0, 1.5), (1.5, 2.2), (2.2, 3.0), (3.0, 4.0), (4.0, 10)]
        rate_colors = ['#FF6B6B', '#FF8E53', '#4ECDC4', '#FF8E53', '#FF6B6B']
        
        current_category = 'Normal'
        current_idx = 2
        for i, (min_r, max_r) in enumerate(rate_ranges):
            if min_r <= speaking_rate < max_r:
                current_category = rate_categories[i]
                current_idx = i
                break
        
        # Create enhanced bar chart
        bar_colors = [rate_colors[i] if i == current_idx else 'lightgray' 
                     for i in range(len(rate_categories))]
        
        bars = ax3.bar(rate_categories, [1]*5, color=bar_colors, alpha=0.8,
                      edgecolor='black', linewidth=1)
        
        # Highlight current category
        bars[current_idx].set_edgecolor('black')
        bars[current_idx].set_linewidth(3)
        
        ax3.set_title(f'Speaking Rate Analysis\n{speaking_rate:.2f} units/sec', 
                     fontsize=12, fontweight='bold', color=self.colors['primary'])
        ax3.set_ylabel('Category Level')
        ax3.tick_params(axis='x', rotation=45)
        
        # Add rate indicator line
        ax3.axhline(y=0.8, color='red', linestyle='--', linewidth=1,
                   label=f'Current Rate')
        ax3.legend()
        
        # 4. Characteristics breakdown
        ax4 = fig.add_subplot(gs[1, :2])
        
        if characteristics:
            # Create horizontal bar chart for characteristics
            char_display = [char.replace('_', ' ').title() for char in characteristics]
            char_values = [1] * len(char_display)  # Placeholder values
            
            colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(char_display)))
            bars = ax4.barh(char_display, char_values, color=colors, alpha=0.8)
            
            ax4.set_xlim(0, 1.2)
            ax4.set_xlabel('Presence/Strength', fontsize=10, fontweight='bold')
            ax4.set_title('Speaking Characteristics Profile', fontsize=12, fontweight='bold',
                         color=self.colors['primary'])
            
            # Add characteristic descriptions
            for i, bar in enumerate(bars):
                ax4.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
                        '✓ Detected', va='center', fontsize=9, fontweight='bold',
                        color='green')
        else:
            ax4.text(0.5, 0.5, 'No specific characteristics detected', 
                    ha='center', va='center', fontsize=12, transform=ax4.transAxes)
            ax4.set_title('Speaking Characteristics', fontsize=12, fontweight='bold',
                         color=self.colors['primary'])
        
        # 5. Style summary panel
        ax5 = fig.add_subplot(gs[1, 2])
        ax5.axis('off')
        
        # Style classification box
        style_display = primary_style.replace('_', ' ').title()
        style_color = self.colors['engagement']
        
        style_box = {
            'boxstyle': 'round,pad=1.5',
            'facecolor': style_color,
            'alpha': 0.2,
            'edgecolor': style_color,
            'linewidth': 3
        }
        
        ax5.text(0.5, 0.9, 'PRIMARY STYLE', ha='center', va='top', 
                fontsize=12, fontweight='bold', transform=ax5.transAxes)
        
        ax5.text(0.5, 0.75, style_display, ha='center', va='center', 
                fontsize=14, fontweight='bold', color=style_color,
                transform=ax5.transAxes, bbox=style_box)
        
        # Engagement metrics
        ax5.text(0.1, 0.55, 'Engagement Metrics:', fontsize=10, fontweight='bold', 
                transform=ax5.transAxes)
        ax5.text(0.1, 0.45, f'• Level: {engagement_level.upper()}', fontsize=9, 
                transform=ax5.transAxes)
        ax5.text(0.1, 0.38, f'• Score: {engagement_score:.3f}', fontsize=9, 
                transform=ax5.transAxes)
        
        # Speaking rate context
        ax5.text(0.1, 0.28, f'• Rate: {current_category}', fontsize=9, 
                color=rate_colors[current_idx], fontweight='bold',
                transform=ax5.transAxes)
        ax5.text(0.1, 0.21, f'• Speed: {speaking_rate:.2f} u/s', fontsize=9, 
                transform=ax5.transAxes)
        
        # 6. Comprehensive summary panel
        ax6 = fig.add_subplot(gs[2, :])
        ax6.axis('off')
        
        # Title
        ax6.text(0.02, 0.85, 'Speaking Style Analysis Summary:', 
                fontsize=14, fontweight='bold', color=self.colors['primary'],
                transform=ax6.transAxes)
        
        # Summary text
        summary_text = f"Speaker demonstrates a {style_display.lower()} speaking style with {engagement_level} engagement levels. "
        summary_text += f"Speaking rate is classified as {current_category.lower()} ({speaking_rate:.2f} units/second). "
        
        if characteristics:
            summary_text += f"Key characteristics include: {', '.join(characteristics[:3])}."
        
        wrapped_summary = self._wrap_text(summary_text, 120)
        ax6.text(0.02, 0.65, wrapped_summary, fontsize=10, 
                transform=ax6.transAxes, verticalalignment='top')
        
        # Recommendations
        ax6.text(0.02, 0.35, 'Recommendations:', 
                fontsize=12, fontweight='bold', color=self.colors['primary'],
                transform=ax6.transAxes)
        
        recommendations = []
        if engagement_score < 0.5:
            recommendations.append("Consider increasing vocal variety and energy to improve engagement")
        if speaking_rate > 3.5:
            recommendations.append("Consider slowing down speech rate for better comprehension")
        elif speaking_rate < 2.0:
            recommendations.append("Consider increasing speech pace to maintain listener attention")
        
        if not recommendations:
            recommendations.append("Speaking style appears well-balanced and effective")
        
        for i, rec in enumerate(recommendations[:3]):
            ax6.text(0.05, 0.25 - i*0.07, f'• {rec}', 
                    fontsize=9, transform=ax6.transAxes)
        
        plt.suptitle('Comprehensive Speaking Style Analysis', 
                    fontsize=18, fontweight='bold', color=self.colors['primary'], y=0.98)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        
        plt.show()
        return fig
    
    def create_sentiment_analysis(self, sentiment_results, save_path=None):
        """Enhanced sentiment analysis visualization"""
        
        if not sentiment_results:
            print("No sentiment data available")
            return None
            
        audio_sentiment = sentiment_results.get('audio_sentiment', {})
        text_sentiment = sentiment_results.get('text_sentiment', {})
        combined_sentiment = sentiment_results.get('combined_sentiment', {})
        
        fig, axs = plt.subplots(2, 3, figsize=(16, 10))
        fig.patch.set_facecolor('white')
        
        # 1. Audio sentiment gauge
        if audio_sentiment:
            audio_score = audio_sentiment.get('sentiment_score', 0.5)
            self._create_enhanced_gauge(axs[0, 0], audio_score, "Audio Sentiment", 
                                      self.colors['sentiment'])
        
        # 2. Text sentiment breakdown
        if text_sentiment:
            sentiment_components = ['positive', 'negative', 'neutral']
            component_scores = [text_sentiment.get(comp, 0) for comp in sentiment_components]
            
            colors = ['green', 'red', 'gray']
            bars = axs[0, 1].bar(sentiment_components, component_scores, 
                               color=colors, alpha=0.8)
            axs[0, 1].set_title('Text Sentiment Components', fontsize=12, fontweight='bold')
            axs[0, 1].set_ylabel('Score')
            
            for bar, score in zip(bars, component_scores):
                axs[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                              f'{score:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # 3. Combined sentiment
        if combined_sentiment:
            combined_score = combined_sentiment.get('sentiment_score', 0.5)
            self._create_enhanced_gauge(axs[0, 2], combined_score, "Combined Sentiment", 
                                      self.colors['engagement'])
        
        # 4. Valence and arousal (if available)
        if audio_sentiment.get('valence') is not None:
            valence = audio_sentiment.get('valence', 0)
            arousal = audio_sentiment.get('arousal', 0.5)
            
            # Scatter plot for valence-arousal
            axs[1, 0].scatter(valence, arousal, s=200, c=self.colors['emotion'], 
                            alpha=0.7, edgecolors='black', linewidth=1)
            axs[1, 0].set_xlim(-1, 1)
            axs[1, 0].set_ylim(0, 1)
            axs[1, 0].set_xlabel('Valence')
            axs[1, 0].set_ylabel('Arousal')
            axs[1, 0].set_title('Emotional Space', fontsize=12, fontweight='bold')
            axs[1, 0].grid(True, alpha=0.3)
            axs[1, 0].axhline(y=0.5, color='k', linestyle='--', alpha=0.3)
            axs[1, 0].axvline(x=0, color='k', linestyle='--', alpha=0.3)
        
        # 5. Sentiment comparison
        sentiment_types = ['Audio', 'Text', 'Combined']
        sentiment_values = [
            audio_sentiment.get('sentiment_score', 0) if audio_sentiment else 0,
            text_sentiment.get('compound_score', 0) if text_sentiment else 0,
            combined_sentiment.get('sentiment_score', 0) if combined_sentiment else 0
        ]
        
        bars = axs[1, 1].bar(sentiment_types, sentiment_values, 
                           color=[self.colors['sentiment'], self.colors['confidence'], 
                                 self.colors['engagement']], alpha=0.8)
        axs[1, 1].set_title('Sentiment Comparison', fontsize=12, fontweight='bold')
        axs[1, 1].set_ylabel('Sentiment Score')
        
        for bar, value in zip(bars, sentiment_values):
            axs[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                          f'{value:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # 6. Summary panel
        axs[1, 2].axis('off')
        axs[1, 2].text(0.1, 0.9, 'Sentiment Summary:', fontsize=12, fontweight='bold', 
                      transform=axs[1, 2].transAxes)
        
        if combined_sentiment:
            final_label = combined_sentiment.get('sentiment_label', 'neutral').upper()
            final_score = combined_sentiment.get('sentiment_score', 0.5)
            
            color = 'green' if final_label == 'POSITIVE' else 'red' if final_label == 'NEGATIVE' else 'gray'
            
            axs[1, 2].text(0.1, 0.75, f'Overall: {final_label}', fontsize=10, 
                          fontweight='bold', color=color, transform=axs[1, 2].transAxes)
            axs[1, 2].text(0.1, 0.65, f'Score: {final_score:.3f}', fontsize=9, 
                          transform=axs[1, 2].transAxes)
        
        plt.suptitle('Comprehensive Sentiment Analysis', 
                    fontsize=16, fontweight='bold', color=self.colors['primary'])
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        
        plt.show()
        return fig
    
    def create_filler_analysis(self, filler_results, save_path=None):
        """Enhanced filler word analysis visualization"""
        
        if not filler_results:
            print("No filler data available")
            return None
            
        audio_fillers = filler_results.get('audio_fillers', {})
        text_fillers = filler_results.get('text_fillers', {})
        filler_rate = filler_results.get('filler_rate_per_minute', 0)
        combined_count = filler_results.get('combined_count', 0)
        
        fig, axs = plt.subplots(2, 2, figsize=(14, 10))
        fig.patch.set_facecolor('white')
        
        # 1. Filler rate gauge
        normalized_rate = min(1.0, filler_rate / 30)  # Normalize to 0-1 (30 fillers/min = max)
        self._create_enhanced_gauge(axs[0, 0], normalized_rate, f"Filler Rate\n{filler_rate:.1f}/min", 
                                  self.colors['filler'])
        
        # 2. Filler type breakdown
        if text_fillers and text_fillers.get('fillers'):
            text_filler_list = text_fillers['fillers']
            filler_words = {}
            for filler in text_filler_list:
                word = filler['word']
                filler_words[word] = filler_words.get(word, 0) + 1
            
            if filler_words:
                words = list(filler_words.keys())
                counts = list(filler_words.values())
                
                bars = axs[0, 1].bar(words, counts, color=self.colors['filler'], alpha=0.8)
                axs[0, 1].set_title('Text Filler Words', fontsize=12, fontweight='bold')
                axs[0, 1].set_ylabel('Count')
                
                for bar, count in zip(bars, counts):
                    axs[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                                  str(count), ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # 3. Filler distribution over time (if audio data available)
        if audio_fillers and audio_fillers.get('fillers'):
            audio_filler_list = audio_fillers['fillers']
            
            # Create timeline
            start_times = [f['start'] for f in audio_filler_list]
            durations = [f['duration'] for f in audio_filler_list]
            
            axs[1, 0].scatter(start_times, durations, alpha=0.6, s=50, 
                            c=self.colors['filler'])
            axs[1, 0].set_xlabel('Time (seconds)')
            axs[1, 0].set_ylabel('Filler Duration (seconds)')
            axs[1, 0].set_title('Filler Distribution Over Time', fontsize=12, fontweight='bold')
            axs[1, 0].grid(True, alpha=0.3)
        
        # 4. Filler analysis summary
        axs[1, 1].axis('off')
        
        # Create summary
        axs[1, 1].text(0.1, 0.9, 'Filler Analysis Summary:', fontsize=12, fontweight='bold', 
                      transform=axs[1, 1].transAxes)
        
        # Rate assessment
        if filler_rate < 5:
            rate_assessment = "Excellent (Very Low)"
            rate_color = 'green'
        elif filler_rate < 10:
            rate_assessment = "Good (Low)"
            rate_color = 'orange'
        elif filler_rate < 20:
            rate_assessment = "Fair (Moderate)"
            rate_color = 'orange'
        else:
            rate_assessment = "Needs Improvement (High)"
            rate_color = 'red'
        
        axs[1, 1].text(0.1, 0.75, f'Rate Assessment: {rate_assessment}', fontsize=10, 
                      color=rate_color, fontweight='bold', transform=axs[1, 1].transAxes)
        
        axs[1, 1].text(0.1, 0.65, f'Total Fillers: {combined_count}', fontsize=9, 
                      transform=axs[1, 1].transAxes)
        axs[1, 1].text(0.1, 0.55, f'Rate: {filler_rate:.2f} per minute', fontsize=9, 
                      transform=axs[1, 1].transAxes)
        
        # Recommendations
        axs[1, 1].text(0.1, 0.4, 'Recommendations:', fontsize=10, fontweight='bold', 
                      transform=axs[1, 1].transAxes)
        
        if filler_rate > 15:
            axs[1, 1].text(0.1, 0.3, '• Practice speaking more slowly', fontsize=9, 
                          transform=axs[1, 1].transAxes)
            axs[1, 1].text(0.1, 0.25, '• Use pauses instead of fillers', fontsize=9, 
                          transform=axs[1, 1].transAxes)
        else:
            axs[1, 1].text(0.1, 0.3, '• Maintain current fluency level', fontsize=9, 
                          transform=axs[1, 1].transAxes)
        
        plt.suptitle('Comprehensive Filler Word Analysis', 
                    fontsize=16, fontweight='bold', color=self.colors['primary'])
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        
        plt.show()
        return fig
    
    def create_comprehensive_dashboard(self, results, save_path=None):
        """Create an ultimate comprehensive dashboard with all metrics - OPTIMIZED VERSION"""
        
        # Reduced figure size to prevent overlapping
        fig = plt.figure(figsize=(16, 12))  # Reduced from (21, 18)
        fig.patch.set_facecolor('white')
        
        # Create simplified grid layout
        gs = fig.add_gridspec(3, 4, height_ratios=[2, 2, 1], width_ratios=[2, 1, 1, 2])
        
        # 1. Main radar chart (top left, smaller)
        ax_radar = fig.add_subplot(gs[0, 0], projection='polar')
        metrics = self._extract_normalized_metrics(results)
        
        if metrics:
            self._plot_enhanced_radar_subplot(ax_radar, metrics, "Psychology Profile")
        
        # 2. Compact mini gauge section (top right)
        gauge_titles = ["Emotion", "Confidence", "Truthfulness", "Engagement"]
        gauge_values = [
            results.get('emotions', {}).get('confidence', 0.5),
            results.get('confidence', {}).get('overall_confidence_score', 0.5),
            1 - results.get('deception', {}).get('deception_probability', 0.5),
            results.get('speaking_style', {}).get('engagement_score', 0.5)
        ]
        gauge_colors = [self.colors['emotion'], self.colors['confidence'], 
                    self.colors['confidence'], self.colors['engagement']]
        
        # Create 2x2 mini gauge grid in single subplot
        ax_gauges = fig.add_subplot(gs[0, 1:3])
        ax_gauges.axis('off')
        
        for i, (title, value, color) in enumerate(zip(gauge_titles, gauge_values, gauge_colors)):
            row = i // 2
            col = i % 2
            x_pos = col * 0.5
            y_pos = 1 - (row + 1) * 0.5
            
            # Simple text-based indicators
            circle_color = color if value > 0.5 else 'lightgray'
            ax_gauges.text(x_pos + 0.25, y_pos + 0.3, title, 
                        ha='center', va='center', fontsize=9, fontweight='bold')
            ax_gauges.text(x_pos + 0.25, y_pos + 0.1, f'{value:.2f}', 
                        ha='center', va='center', fontsize=12, fontweight='bold', 
                        color=color)
            
            # Simple circle indicator
            circle = plt.Circle((x_pos + 0.25, y_pos + 0.2), 0.08, 
                            color=circle_color, alpha=0.3)
            ax_gauges.add_patch(circle)
        
        ax_gauges.set_xlim(0, 1)
        ax_gauges.set_ylim(0, 1)
        ax_gauges.set_title('Key Metrics', fontsize=11, fontweight='bold', pad=10)
        
        # 3. Top 5 emotions only (middle left)
        if results.get('emotions'):
            ax_emotion = fig.add_subplot(gs[1, 0])
            emotion_scores = results['emotions'].get('emotion_scores', {})
            
            if emotion_scores:
                sorted_emotions = sorted(emotion_scores.items(), key=lambda x: x[1], reverse=True)[:5]
                emotions = [e[0] for e in sorted_emotions]
                scores = [e[1] for e in sorted_emotions]
                
                bars = ax_emotion.bar(emotions, scores, color=self.colors['emotion'], alpha=0.7)
                ax_emotion.set_title('Top Emotions', fontsize=10, fontweight='bold')
                ax_emotion.set_ylabel('Score', fontsize=9)
                ax_emotion.tick_params(axis='x', rotation=45, labelsize=8)
                ax_emotion.tick_params(axis='y', labelsize=8)
        
        # 4. Simplified risk assessment (middle center)
        ax_risk = fig.add_subplot(gs[1, 1])
        
        if results.get('deception'):
            deception_prob = results['deception'].get('deception_probability', 0.5)
            confidence = results.get('confidence', {}).get('overall_confidence_score', 0.5)
            
            risk_score = deception_prob + (1 - confidence)
            ax_risk.scatter(deception_prob, confidence, s=100, c=risk_score, 
                        cmap='Reds', alpha=0.8, edgecolors='black', linewidth=1)
            
            ax_risk.set_xlabel('Deception Prob', fontsize=9)
            ax_risk.set_ylabel('Confidence', fontsize=9)
            ax_risk.set_title('Risk Assessment', fontsize=10, fontweight='bold')
            ax_risk.tick_params(labelsize=8)
            ax_risk.grid(True, alpha=0.3)
        
        # 5. Top 4 speaking characteristics (middle right)
        ax_chars = fig.add_subplot(gs[1, 2])
        
        if results.get('speaking_style'):
            characteristics = results['speaking_style'].get('characteristics', [])
            speaking_rate = results['speaking_style'].get('speaking_rate', 2.0)
            
            if characteristics:
                char_names = [char.replace('_', ' ').title() for char in characteristics[:4]]
                char_values = [1] * len(char_names)
                
                bars = ax_chars.barh(char_names, char_values, 
                                color=self.colors['engagement'], alpha=0.7)
                ax_chars.set_title('Speech Traits', fontsize=10, fontweight='bold')
                ax_chars.tick_params(labelsize=8)
        
        # 6. Compact summary panel (bottom)
        ax_summary = fig.add_subplot(gs[2, :])
        ax_summary.axis('off')
        
        summary_stats = self._generate_dashboard_summary(results)
        
        ax_summary.text(0.02, 0.9, 'Analysis Summary:', 
                    fontsize=12, fontweight='bold', color=self.colors['primary'],
                    transform=ax_summary.transAxes)
        
        # Single line compact summary
        stats_text = []
        for key, value in list(summary_stats.items())[:4]:
            stats_text.append(f"{key}: {value}")
        summary_line = " | ".join(stats_text)
        
        ax_summary.text(0.02, 0.6, summary_line, fontsize=10,
                    transform=ax_summary.transAxes)
        
        # Overall assessment (truncated)
        overall_score = np.mean(list(metrics.values())) if metrics else 0.5
        assessment = self._get_overall_assessment(overall_score).split('.')[0] + '.'
        
        ax_summary.text(0.02, 0.3, f'Overall: {assessment}', fontsize=10,
                    transform=ax_summary.transAxes,
                    bbox=dict(boxstyle="round,pad=0.5", facecolor=self.colors['confidence'], 
                                alpha=0.2))
        
        # Compact title
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        fig.suptitle(f'Audio Psychology Analysis Dashboard - {timestamp}', 
                    fontsize=14, fontweight='bold', color=self.colors['primary'], y=0.95)
        
        plt.tight_layout()
        plt.subplots_adjust(top=0.92)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        
        plt.show()
        return fig
    
    # Helper methods
    
    def _extract_normalized_metrics(self, results):
        """Extract and normalize key metrics for radar chart"""
        metrics = {}
        
        # Emotion confidence
        if results.get('emotions'):
            metrics['Emotion Recognition'] = results['emotions'].get('confidence', 0.5)
        
        # Deception (inverted - lower is better)
        if results.get('deception'):
            metrics['Truthfulness'] = 1 - results['deception'].get('deception_probability', 0.5)
        
        # Confidence
        if results.get('confidence'):
            metrics['Voice Confidence'] = results['confidence'].get('overall_confidence_score', 0.5)
        
        # Engagement
        if results.get('speaking_style'):
            metrics['Engagement Level'] = results['speaking_style'].get('engagement_score', 0.5)
        
        # Sentiment (normalized to 0-1)
        if results.get('sentiment'):
            sentiment_data = results['sentiment'].get('combined_sentiment', {})
            sentiment_score = sentiment_data.get('sentiment_score', 0.5)
            metrics['Sentiment Positivity'] = sentiment_score
        
        # Fluency (inverted filler rate)
        if results.get('fillers'):
            filler_rate = results['fillers'].get('filler_rate_per_minute', 5)
            metrics['Speech Fluency'] = max(0, min(1, 1 - filler_rate / 25))
        
        return metrics
    
    def _create_enhanced_gauge(self, ax, value, title, color):
        """Create enhanced gauge chart with gradient and professional styling"""
        
        # Create gauge background
        theta_bg = np.linspace(0, np.pi, 100)
        radius = 1
        
        # Background arc
        ax.plot(theta_bg, [radius] * len(theta_bg), color='lightgray', linewidth=9, 
               solid_capstyle='round', alpha=0.3)
        
        # Value arc with gradient effect
        if value > 0:
            theta_val = np.linspace(0, np.pi * value, max(1, int(100 * value)))
            
            # Create gradient colors
            n_segments = len(theta_val) - 1
            if n_segments > 0:
                colors = plt.cm.viridis(np.linspace(0.2, 0.8, n_segments))
                
                for i in range(n_segments):
                    ax.plot(theta_val[i:i+2], [radius, radius], 
                           color=colors[i], linewidth=9, solid_capstyle='round')
        
        # Needle
        needle_angle = np.pi * value
        needle_x = [needle_angle, needle_angle]
        needle_y = [0.1, radius - 0.1]
        
        ax.plot(needle_x, needle_y, color='black', linewidth=2, solid_capstyle='round')
        
        # Needle tip
        ax.plot(needle_angle, radius - 0.05, 'ko', markersize=9, markeredgecolor='white', 
               markeredgewidth=1)
        
        # Center pivot
        ax.plot(np.pi/2, 0.05, 'ko', markersize=7)
        
        # Formatting
        ax.set_xlim(-0.2, np.pi + 0.2)
        ax.set_ylim(-0.1, 1.3)
        ax.set_aspect('equal')
        
        # Remove axes
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        
        # Title and value
        ax.text(np.pi/2, 1.2, title, ha='center', va='bottom', 
               fontsize=12, fontweight='bold', color=self.colors['primary'])
        ax.text(np.pi/2, 0.5, f'{value:.3f}', ha='center', va='center', 
               fontsize=14, fontweight='bold', color=color)
        
        # Add scale labels
        scale_positions = [0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi]
        scale_labels = ['0.0', '0.25', '0.5', '0.75', '1.0']
        
        for pos, label in zip(scale_positions, scale_labels):
            ax.text(pos, radius + 0.05, label, ha='center', va='bottom', 
                   fontsize=9, color=self.colors['secondary'])
    
    def _create_mini_gauge(self, ax, value, title, color):
        """Create smaller gauge for dashboard"""
        
        # Simplified gauge for space efficiency
        theta = np.linspace(0, np.pi, 50)
        ax.plot(theta, [1] * len(theta), color='lightgray', linewidth=4, alpha=0.3)
        
        if value > 0:
            theta_val = np.linspace(0, np.pi * value, max(1, int(50 * value)))
            ax.plot(theta_val, [1] * len(theta_val), color=color, linewidth=4)
        
        # Simple needle
        needle_angle = np.pi * value
        ax.plot([needle_angle, needle_angle], [0, 1], color='black', linewidth=1)
        
        ax.set_xlim(-0.1, np.pi + 0.1)
        ax.set_ylim(-0.1, 1.2)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        
        for spine in ax.spines.values():
            spine.set_visible(False)
        
        ax.text(np.pi/2, 1.1, title, ha='center', va='bottom', 
               fontsize=10, fontweight='bold')
        ax.text(np.pi/2, 0.4, f'{value:.2f}', ha='center', va='center', 
               fontsize=10, fontweight='bold')
    
    def _plot_enhanced_radar_subplot(self, ax, metrics, title):
        """Plot enhanced radar chart on given subplot"""
        
        if not metrics:
            ax.text(0.5, 0.5, 'No metrics available', ha='center', va='center',
                   transform=ax.transAxes, fontsize=12)
            return
            
        labels = list(metrics.keys())
        values = list(metrics.values())
        
        num_vars = len(labels)
        angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
        values += values[:1]
        angles += angles[:1]
        
        # Enhanced styling
        ax.plot(angles, values, color=self.colors['confidence'], linewidth=2, 
               marker='o', markersize=7, markerfacecolor='white',
               markeredgecolor=self.colors['confidence'], markeredgewidth=1)
        ax.fill(angles, values, color=self.colors['confidence'], alpha=0.2)
        
        # Customize axes
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, fontsize=9, fontweight='bold')
        ax.set_ylim(0, 1)
        ax.set_yticks(np.arange(0.2, 1.1, 0.2))
        ax.set_yticklabels([f'{i:.1f}' for i in np.arange(0.2, 1.1, 0.2)], fontsize=9)
        
        ax.grid(True, alpha=0.3)
        ax.set_title(title, fontsize=14, fontweight='bold', color=self.colors['primary'], pad=18)
    
    def _get_confidence_color(self, score):
        """Get color based on confidence score"""
        if score >= 0.8:
            return 'green'
        elif score >= 0.6:
            return 'orange'
        elif score >= 0.4:
            return 'red'
        else:
            return 'darkred'
    
    def _wrap_text(self, text, width):
        """Simple text wrapping function"""
        words = text.split()
        lines = []
        current_line = []
        current_length = 0
        
        for word in words:
            if current_length + len(word) + 1 <= width:
                current_line.append(word)
                current_length += len(word) + 1
            else:
                if current_line:
                    lines.append(' '.join(current_line))
                current_line = [word]
                current_length = len(word)
        
        if current_line:
            lines.append(' '.join(current_line))
        
        return '\n'.join(lines)
    
    def _generate_dashboard_summary(self, results):
        """Generate summary statistics for dashboard"""
        
        summary = {}
        
        # Primary emotion
        if results.get('emotions'):
            summary['Primary Emotion'] = results['emotions'].get('primary_emotion', 'Unknown').title()
        
        # Confidence level
        if results.get('confidence'):
            summary['Confidence Level'] = results['confidence'].get('confidence_level', 'Unknown').replace('_', ' ').title()
        
        # Deception risk
        if results.get('deception'):
            prob = results['deception'].get('deception_probability', 0.5)
            if prob < 0.3:
                risk = 'Low Risk'
            elif prob < 0.6:
                risk = 'Medium Risk'
            else:
                risk = 'High Risk'
            summary['Deception Risk'] = risk
        
        # Speaking style
        if results.get('speaking_style'):
            summary['Speaking Style'] = results['speaking_style'].get('primary_style', 'Unknown').replace('_', ' ').title()
        
        # Engagement level
        if results.get('speaking_style'):
            summary['Engagement'] = results['speaking_style'].get('engagement_level', 'Unknown').title()
        
        # Filler rate
        if results.get('fillers'):
            rate = results['fillers'].get('filler_rate_per_minute', 0)
            summary['Filler Rate'] = f'{rate:.1f}/min'
        
        return summary
    
    def _get_overall_assessment(self, score):
        """Generate overall assessment based on average score"""
        
        if score >= 0.8:
            return "Excellent - High quality speech patterns across all metrics. Strong communication skills demonstrated."
        elif score >= 0.65:
            return "Good - Above average performance with some areas of strength. Minor improvements possible."
        elif score >= 0.5:
            return "Average - Acceptable speech patterns with room for improvement in several areas."
        elif score >= 0.35:
            return "Below Average - Several areas need attention. Consider speech coaching or practice."
        else:
            return "Poor - Significant improvements needed across multiple speech quality metrics."


# Main visualization function for easy use
def visualize_audio_analysis_detailed(results, audio_data=None, sr=None):
    """
    Main function to create all detailed visualizations from analysis results
    """
    visualizer = AudioPsychologyVisualizerDetailed()
    
    print("🎨 Creating Detailed Audio Psychology Visualizations...")
    
    # Create comprehensive dashboard first
    print("📊 1. Comprehensive Dashboard")
    visualizer.create_comprehensive_dashboard(results)
    
    # Create detailed radar chart
    print("🕸️ 2. Enhanced Radar Chart")  
    visualizer.create_radar_chart(results)
    
    # Create individual detailed analysis charts
    if results.get('emotions'):
        print("🎭 3. Detailed Emotion Analysis")
        visualizer.create_emotion_wheel(results['emotions'])
    
    if results.get('confidence'):
        print("💪 4. Comprehensive Confidence Analysis")
        visualizer.create_confidence_dashboard(results['confidence'])
    
    if results.get('deception'):
        print("🕵️ 5. Advanced Deception Analysis")
        visualizer.create_deception_analysis(results['deception'])
    
    if results.get('speaking_style'):
        print("🎤 6. Detailed Speaking Style Analysis")
        visualizer.create_speaking_style_analysis(results['speaking_style'])
    
    if results.get('sentiment'):
        print("😊 7. Comprehensive Sentiment Analysis")
        visualizer.create_sentiment_analysis(results['sentiment'])
    
    if results.get('fillers'):
        print("🗣️ 8. Detailed Filler Analysis")
        visualizer.create_filler_analysis(results['fillers'])
    
    print("✅ All detailed visualizations created successfully!")
    
    return visualizer


# Example usage with sample data
if __name__ == "__main__":
    # Sample results structure
    sample_results = {
  "emotions": {
    "primary_emotion": "happy",
    "confidence": 0.30769230532544384,
    "emotion_scores": {
      "happy": 0.30769230532544384,
      "sad": 0.23076922899408284,
      "angry": 0.23076922899408284,
      "fearful": 0,
      "calm": 0,
      "neutral": 0.07692307633136096,
      "surprised": 0,
      "disgust": 0.15384615266272192
    },
    "valence": -0.33333333333333326,
    "arousal": 0.5384615384615384,
    "features": {
      "F0semitoneFrom27.5Hz_sma3nz_amean": 25.398834228515625,
      "F0semitoneFrom27.5Hz_sma3nz_stddevNorm": 0.163776695728302,
      "F0semitoneFrom27.5Hz_sma3nz_percentile20.0": 24.38681983947754,
      "F0semitoneFrom27.5Hz_sma3nz_percentile50.0": 26.216537475585938,
      "F0semitoneFrom27.5Hz_sma3nz_percentile80.0": 27.540863037109375,
      "F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2": 3.154043197631836,
      "F0semitoneFrom27.5Hz_sma3nz_meanRisingSlope": 321.321533203125,
      "F0semitoneFrom27.5Hz_sma3nz_stddevRisingSlope": 429.9610595703125,
      "F0semitoneFrom27.5Hz_sma3nz_meanFallingSlope": 175.2729949951172,
      "F0semitoneFrom27.5Hz_sma3nz_stddevFallingSlope": 424.4355773925781,
      "loudness_sma3_amean": 0.5367891788482666,
      "loudness_sma3_stddevNorm": 0.7765412926673889,
      "loudness_sma3_percentile20.0": 0.21141958236694336,
      "loudness_sma3_percentile50.0": 0.2869245707988739,
      "loudness_sma3_percentile80.0": 0.9220898747444153,
      "loudness_sma3_pctlrange0-2": 0.7106702923774719,
      "loudness_sma3_meanRisingSlope": 9.934245109558105,
      "loudness_sma3_stddevRisingSlope": 5.842768669128418,
      "loudness_sma3_meanFallingSlope": 6.683823585510254,
      "loudness_sma3_stddevFallingSlope": 3.805147886276245,
      "spectralFlux_sma3_amean": 0.38484567403793335,
      "spectralFlux_sma3_stddevNorm": 1.0411208868026733,
      "mfcc1_sma3_amean": 28.481657028198242,
      "mfcc1_sma3_stddevNorm": 0.4586266875267029,
      "mfcc2_sma3_amean": 12.125167846679688,
      "mfcc2_sma3_stddevNorm": 0.947922945022583,
      "mfcc3_sma3_amean": 14.49470329284668,
      "mfcc3_sma3_stddevNorm": 0.9539199471473694,
      "mfcc4_sma3_amean": -1.223023533821106,
      "mfcc4_sma3_stddevNorm": -9.290997505187988,
      "jitterLocal_sma3nz_amean": 0.03674738481640816,
      "jitterLocal_sma3nz_stddevNorm": 2.0820765495300293,
      "shimmerLocaldB_sma3nz_amean": 1.3986800909042358,
      "shimmerLocaldB_sma3nz_stddevNorm": 0.6975535750389099,
      "HNRdBACF_sma3nz_amean": 3.854627847671509,
      "HNRdBACF_sma3nz_stddevNorm": 1.0428752899169922,
      "logRelF0-H1-H2_sma3nz_amean": 4.729794025421143,
      "logRelF0-H1-H2_sma3nz_stddevNorm": 2.6739046573638916,
      "logRelF0-H1-A3_sma3nz_amean": 26.64825439453125,
      "logRelF0-H1-A3_sma3nz_stddevNorm": 0.4686312973499298,
      "F1frequency_sma3nz_amean": 547.750244140625,
      "F1frequency_sma3nz_stddevNorm": 0.3156437575817108,
      "F1bandwidth_sma3nz_amean": 1237.524169921875,
      "F1bandwidth_sma3nz_stddevNorm": 0.1861531287431717,
      "F1amplitudeLogRelF0_sma3nz_amean": -108.35324096679688,
      "F1amplitudeLogRelF0_sma3nz_stddevNorm": -0.8441333174705505,
      "F2frequency_sma3nz_amean": 1614.9537353515625,
      "F2frequency_sma3nz_stddevNorm": 0.17385117709636688,
      "F2bandwidth_sma3nz_amean": 983.458984375,
      "F2bandwidth_sma3nz_stddevNorm": 0.41720184683799744,
      "F2amplitudeLogRelF0_sma3nz_amean": -116.37622833251953,
      "F2amplitudeLogRelF0_sma3nz_stddevNorm": -0.709421694278717,
      "F3frequency_sma3nz_amean": 2630.452392578125,
      "F3frequency_sma3nz_stddevNorm": 0.11881374567747116,
      "F3bandwidth_sma3nz_amean": 847.8409423828125,
      "F3bandwidth_sma3nz_stddevNorm": 0.40621843934059143,
      "F3amplitudeLogRelF0_sma3nz_amean": -117.3922348022461,
      "F3amplitudeLogRelF0_sma3nz_stddevNorm": -0.6942353248596191,
      "alphaRatioV_sma3nz_amean": -21.392736434936523,
      "alphaRatioV_sma3nz_stddevNorm": -0.39357879757881165,
      "hammarbergIndexV_sma3nz_amean": 27.78486442565918,
      "hammarbergIndexV_sma3nz_stddevNorm": 0.3582386076450348,
      "slopeV0-500_sma3nz_amean": 0.03411111235618591,
      "slopeV0-500_sma3nz_stddevNorm": 1.1248749494552612,
      "slopeV500-1500_sma3nz_amean": -0.037521105259656906,
      "slopeV500-1500_sma3nz_stddevNorm": -0.42334139347076416,
      "spectralFluxV_sma3nz_amean": 0.6357573866844177,
      "spectralFluxV_sma3nz_stddevNorm": 0.6553272008895874,
      "mfcc1V_sma3nz_amean": 33.98802947998047,
      "mfcc1V_sma3nz_stddevNorm": 0.3325888216495514,
      "mfcc2V_sma3nz_amean": 16.367998123168945,
      "mfcc2V_sma3nz_stddevNorm": 0.7203280925750732,
      "mfcc3V_sma3nz_amean": 19.063474655151367,
      "mfcc3V_sma3nz_stddevNorm": 0.8827200531959534,
      "mfcc4V_sma3nz_amean": -0.5461152791976929,
      "mfcc4V_sma3nz_stddevNorm": -25.980070114135742,
      "alphaRatioUV_sma3nz_amean": -12.362948417663574,
      "hammarbergIndexUV_sma3nz_amean": 17.639482498168945,
      "slopeUV0-500_sma3nz_amean": 0.006461610551923513,
      "slopeUV500-1500_sma3nz_amean": -0.02062627114355564,
      "spectralFluxUV_sma3nz_amean": 0.14661036431789398,
      "loudnessPeaksPerSec": 2.106935739517212,
      "VoicedSegmentsPerSec": 2.7572388648986816,
      "MeanVoicedSegmentLengthSec": 0.167243093252182,
      "StddevVoicedSegmentLengthSec": 0.2018136978149414,
      "MeanUnvoicedSegmentLength": 0.187392458319664,
      "StddevUnvoicedSegmentLength": 0.19049286842346191,
      "equivalentSoundLevel_dBp": -21.295154571533203
    }
  },
  "deception": {
    "deception_probability": 0.2,
    "is_deceptive": False,
    "confidence": 0.8,
    "indicators": [
      "Low HNR: 3.9dB (poor voice quality)",
      "Excessive pauses: 221 (hesitation)"
    ],
    "explanation": "Speech patterns appear normal: Low HNR: 3.9dB (poor \r\nvoice quality); Excessive pauses: 221 (hesitation)",
    "features": {
      "F0semitoneFrom27.5Hz_sma3nz_amean": 25.398834228515625,
      "F0semitoneFrom27.5Hz_sma3nz_stddevNorm": 0.163776695728302,
      "F0semitoneFrom27.5Hz_sma3nz_percentile20.0": 24.38681983947754,
      "F0semitoneFrom27.5Hz_sma3nz_percentile50.0": 26.216537475585938,
      "F0semitoneFrom27.5Hz_sma3nz_percentile80.0": 27.540863037109375,
      "F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2": 3.154043197631836,
      "F0semitoneFrom27.5Hz_sma3nz_meanRisingSlope": 321.321533203125,
      "F0semitoneFrom27.5Hz_sma3nz_stddevRisingSlope": 429.9610595703125,
      "F0semitoneFrom27.5Hz_sma3nz_meanFallingSlope": 175.2729949951172,
      "F0semitoneFrom27.5Hz_sma3nz_stddevFallingSlope": 424.4355773925781,
      "loudness_sma3_amean": 0.5367891788482666,
      "loudness_sma3_stddevNorm": 0.7765412926673889,
      "loudness_sma3_percentile20.0": 0.21141958236694336,
      "loudness_sma3_percentile50.0": 0.2869245707988739,
      "loudness_sma3_percentile80.0": 0.9220898747444153,
      "loudness_sma3_pctlrange0-2": 0.7106702923774719,
      "loudness_sma3_meanRisingSlope": 9.934245109558105,
      "loudness_sma3_stddevRisingSlope": 5.842768669128418,
      "loudness_sma3_meanFallingSlope": 6.683823585510254,
      "loudness_sma3_stddevFallingSlope": 3.805147886276245,
      "spectralFlux_sma3_amean": 0.38484567403793335,
      "spectralFlux_sma3_stddevNorm": 1.0411208868026733,
      "mfcc1_sma3_amean": 28.481657028198242,
      "mfcc1_sma3_stddevNorm": 0.4586266875267029,
      "mfcc2_sma3_amean": 12.125167846679688,
      "mfcc2_sma3_stddevNorm": 0.947922945022583,
      "mfcc3_sma3_amean": 14.49470329284668,
      "mfcc3_sma3_stddevNorm": 0.9539199471473694,
      "mfcc4_sma3_amean": -1.223023533821106,
      "mfcc4_sma3_stddevNorm": -9.290997505187988,
      "jitterLocal_sma3nz_amean": 0.03674738481640816,
      "jitterLocal_sma3nz_stddevNorm": 2.0820765495300293,
      "shimmerLocaldB_sma3nz_amean": 1.3986800909042358,
      "shimmerLocaldB_sma3nz_stddevNorm": 0.6975535750389099,
      "HNRdBACF_sma3nz_amean": 3.854627847671509,
      "HNRdBACF_sma3nz_stddevNorm": 1.0428752899169922,
      "logRelF0-H1-H2_sma3nz_amean": 4.729794025421143,
      "logRelF0-H1-H2_sma3nz_stddevNorm": 2.6739046573638916,
      "logRelF0-H1-A3_sma3nz_amean": 26.64825439453125,
      "logRelF0-H1-A3_sma3nz_stddevNorm": 0.4686312973499298,
      "F1frequency_sma3nz_amean": 547.750244140625,
      "F1frequency_sma3nz_stddevNorm": 0.3156437575817108,
      "F1bandwidth_sma3nz_amean": 1237.524169921875,
      "F1bandwidth_sma3nz_stddevNorm": 0.1861531287431717,
      "F1amplitudeLogRelF0_sma3nz_amean": -108.35324096679688,
      "F1amplitudeLogRelF0_sma3nz_stddevNorm": -0.8441333174705505,
      "F2frequency_sma3nz_amean": 1614.9537353515625,
      "F2frequency_sma3nz_stddevNorm": 0.17385117709636688,
      "F2bandwidth_sma3nz_amean": 983.458984375,
      "F2bandwidth_sma3nz_stddevNorm": 0.41720184683799744,
      "F2amplitudeLogRelF0_sma3nz_amean": -116.37622833251953,
      "F2amplitudeLogRelF0_sma3nz_stddevNorm": -0.709421694278717,
      "F3frequency_sma3nz_amean": 2630.452392578125,
      "F3frequency_sma3nz_stddevNorm": 0.11881374567747116,
      "F3bandwidth_sma3nz_amean": 847.8409423828125,
      "F3bandwidth_sma3nz_stddevNorm": 0.40621843934059143,
      "F3amplitudeLogRelF0_sma3nz_amean": -117.3922348022461,
      "F3amplitudeLogRelF0_sma3nz_stddevNorm": -0.6942353248596191,
      "alphaRatioV_sma3nz_amean": -21.392736434936523,
      "alphaRatioV_sma3nz_stddevNorm": -0.39357879757881165,
      "hammarbergIndexV_sma3nz_amean": 27.78486442565918,
      "hammarbergIndexV_sma3nz_stddevNorm": 0.3582386076450348,
      "slopeV0-500_sma3nz_amean": 0.03411111235618591,
      "slopeV0-500_sma3nz_stddevNorm": 1.1248749494552612,
      "slopeV500-1500_sma3nz_amean": -0.037521105259656906,
      "slopeV500-1500_sma3nz_stddevNorm": -0.42334139347076416,
      "spectralFluxV_sma3nz_amean": 0.6357573866844177,
      "spectralFluxV_sma3nz_stddevNorm": 0.6553272008895874,
      "mfcc1V_sma3nz_amean": 33.98802947998047,
      "mfcc1V_sma3nz_stddevNorm": 0.3325888216495514,
      "mfcc2V_sma3nz_amean": 16.367998123168945,
      "mfcc2V_sma3nz_stddevNorm": 0.7203280925750732,
      "mfcc3V_sma3nz_amean": 19.063474655151367,
      "mfcc3V_sma3nz_stddevNorm": 0.8827200531959534,
      "mfcc4V_sma3nz_amean": -0.5461152791976929,
      "mfcc4V_sma3nz_stddevNorm": -25.980070114135742,
      "alphaRatioUV_sma3nz_amean": -12.362948417663574,
      "hammarbergIndexUV_sma3nz_amean": 17.639482498168945,
      "slopeUV0-500_sma3nz_amean": 0.006461610551923513,
      "slopeUV500-1500_sma3nz_amean": -0.02062627114355564,
      "spectralFluxUV_sma3nz_amean": 0.14661036431789398,
      "loudnessPeaksPerSec": 2.106935739517212,
      "VoicedSegmentsPerSec": 2.7572388648986816,
      "MeanVoicedSegmentLengthSec": 0.167243093252182,
      "StddevVoicedSegmentLengthSec": 0.2018136978149414,
      "MeanUnvoicedSegmentLength": 0.187392458319664,
      "StddevUnvoicedSegmentLength": 0.19049286842346191,
      "equivalentSoundLevel_dBp": -21.295154571533203
    }
  },
  "confidence": {
    "overall_confidence_score": 0.6500252581809568,
    "confidence_level": "high",
    "confidence_components": {
      "pitch_stability": 0.5497878295903161,
      "energy_consistency": 0.5628915039168887,
      "articulation_clarity": 0.75,
      "voicing_confidence": 0.8,
      "rate_confidence": 1,
      "energy_confidence": 0.3
    },
    "interpretation": "Moderately confident speech patterns; clear articulation",
    "features": {
      "F0semitoneFrom27.5Hz_sma3nz_amean": 25.398834228515625,
      "F0semitoneFrom27.5Hz_sma3nz_stddevNorm": 0.163776695728302,
      "F0semitoneFrom27.5Hz_sma3nz_percentile20.0": 24.38681983947754,
      "F0semitoneFrom27.5Hz_sma3nz_percentile50.0": 26.216537475585938,
      "F0semitoneFrom27.5Hz_sma3nz_percentile80.0": 27.540863037109375,
      "F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2": 3.154043197631836,
      "F0semitoneFrom27.5Hz_sma3nz_meanRisingSlope": 321.321533203125,
      "F0semitoneFrom27.5Hz_sma3nz_stddevRisingSlope": 429.9610595703125,
      "F0semitoneFrom27.5Hz_sma3nz_meanFallingSlope": 175.2729949951172,
      "F0semitoneFrom27.5Hz_sma3nz_stddevFallingSlope": 424.4355773925781,
      "loudness_sma3_amean": 0.5367891788482666,
      "loudness_sma3_stddevNorm": 0.7765412926673889,
      "loudness_sma3_percentile20.0": 0.21141958236694336,
      "loudness_sma3_percentile50.0": 0.2869245707988739,
      "loudness_sma3_percentile80.0": 0.9220898747444153,
      "loudness_sma3_pctlrange0-2": 0.7106702923774719,
      "loudness_sma3_meanRisingSlope": 9.934245109558105,
      "loudness_sma3_stddevRisingSlope": 5.842768669128418,
      "loudness_sma3_meanFallingSlope": 6.683823585510254,
      "loudness_sma3_stddevFallingSlope": 3.805147886276245,
      "spectralFlux_sma3_amean": 0.38484567403793335,
      "spectralFlux_sma3_stddevNorm": 1.0411208868026733,
      "mfcc1_sma3_amean": 28.481657028198242,
      "mfcc1_sma3_stddevNorm": 0.4586266875267029,
      "mfcc2_sma3_amean": 12.125167846679688,
      "mfcc2_sma3_stddevNorm": 0.947922945022583,
      "mfcc3_sma3_amean": 14.49470329284668,
      "mfcc3_sma3_stddevNorm": 0.9539199471473694,
      "mfcc4_sma3_amean": -1.223023533821106,
      "mfcc4_sma3_stddevNorm": -9.290997505187988,
      "jitterLocal_sma3nz_amean": 0.03674738481640816,
      "jitterLocal_sma3nz_stddevNorm": 2.0820765495300293,
      "shimmerLocaldB_sma3nz_amean": 1.3986800909042358,
      "shimmerLocaldB_sma3nz_stddevNorm": 0.6975535750389099,
      "HNRdBACF_sma3nz_amean": 3.854627847671509,
      "HNRdBACF_sma3nz_stddevNorm": 1.0428752899169922,
      "logRelF0-H1-H2_sma3nz_amean": 4.729794025421143,
      "logRelF0-H1-H2_sma3nz_stddevNorm": 2.6739046573638916,
      "logRelF0-H1-A3_sma3nz_amean": 26.64825439453125,
      "logRelF0-H1-A3_sma3nz_stddevNorm": 0.4686312973499298,
      "F1frequency_sma3nz_amean": 547.750244140625,
      "F1frequency_sma3nz_stddevNorm": 0.3156437575817108,
      "F1bandwidth_sma3nz_amean": 1237.524169921875,
      "F1bandwidth_sma3nz_stddevNorm": 0.1861531287431717,
      "F1amplitudeLogRelF0_sma3nz_amean": -108.35324096679688,
      "F1amplitudeLogRelF0_sma3nz_stddevNorm": -0.8441333174705505,
      "F2frequency_sma3nz_amean": 1614.9537353515625,
      "F2frequency_sma3nz_stddevNorm": 0.17385117709636688,
      "F2bandwidth_sma3nz_amean": 983.458984375,
      "F2bandwidth_sma3nz_stddevNorm": 0.41720184683799744,
      "F2amplitudeLogRelF0_sma3nz_amean": -116.37622833251953,
      "F2amplitudeLogRelF0_sma3nz_stddevNorm": -0.709421694278717,
      "F3frequency_sma3nz_amean": 2630.452392578125,
      "F3frequency_sma3nz_stddevNorm": 0.11881374567747116,
      "F3bandwidth_sma3nz_amean": 847.8409423828125,
      "F3bandwidth_sma3nz_stddevNorm": 0.40621843934059143,
      "F3amplitudeLogRelF0_sma3nz_amean": -117.3922348022461,
      "F3amplitudeLogRelF0_sma3nz_stddevNorm": -0.6942353248596191,
      "alphaRatioV_sma3nz_amean": -21.392736434936523,
      "alphaRatioV_sma3nz_stddevNorm": -0.39357879757881165,
      "hammarbergIndexV_sma3nz_amean": 27.78486442565918,
      "hammarbergIndexV_sma3nz_stddevNorm": 0.3582386076450348,
      "slopeV0-500_sma3nz_amean": 0.03411111235618591,
      "slopeV0-500_sma3nz_stddevNorm": 1.1248749494552612,
      "slopeV500-1500_sma3nz_amean": -0.037521105259656906,
      "slopeV500-1500_sma3nz_stddevNorm": -0.42334139347076416,
      "spectralFluxV_sma3nz_amean": 0.6357573866844177,
      "spectralFluxV_sma3nz_stddevNorm": 0.6553272008895874,
      "mfcc1V_sma3nz_amean": 33.98802947998047,
      "mfcc1V_sma3nz_stddevNorm": 0.3325888216495514,
      "mfcc2V_sma3nz_amean": 16.367998123168945,
      "mfcc2V_sma3nz_stddevNorm": 0.7203280925750732,
      "mfcc3V_sma3nz_amean": 19.063474655151367,
      "mfcc3V_sma3nz_stddevNorm": 0.8827200531959534,
      "mfcc4V_sma3nz_amean": -0.5461152791976929,
      "mfcc4V_sma3nz_stddevNorm": -25.980070114135742,
      "alphaRatioUV_sma3nz_amean": -12.362948417663574,
      "hammarbergIndexUV_sma3nz_amean": 17.639482498168945,
      "slopeUV0-500_sma3nz_amean": 0.006461610551923513,
      "slopeUV500-1500_sma3nz_amean": -0.02062627114355564,
      "spectralFluxUV_sma3nz_amean": 0.14661036431789398,
      "loudnessPeaksPerSec": 2.106935739517212,
      "VoicedSegmentsPerSec": 2.7572388648986816,
      "MeanVoicedSegmentLengthSec": 0.167243093252182,
      "StddevVoicedSegmentLengthSec": 0.2018136978149414,
      "MeanUnvoicedSegmentLength": 0.187392458319664,
      "StddevUnvoicedSegmentLength": 0.19049286842346191,
      "equivalentSoundLevel_dBp": -21.295154571533203
    }
  },
  "sentiment": {
    "audio_sentiment": {
      "sentiment_label": "negative",
      "sentiment_score": 0.6666666666666666,
      "valence": -0.33333333333333326,
      "arousal": 0.5384615384615384,
      "method": "audio_only"
    },
    "text_sentiment": {
      "sentiment_label": "positive",
      "sentiment_score": 0.9628,
      "compound_score": 0.9628,
      "positive": 0.135,
      "negative": 0.022,
      "neutral": 0.842,
      "text": "So in this video I will show you how you can create and candidate in hierarchy directly via \r\nZohor route. So I am logging in and showing you that there was no job initially in the hierarchy. Like it is a testing seems you haven't posted any job. And then when I go to Zohor route and go in the section of job \r\nopenings and click on create job openings. So there are some required fields like job posting title, blind name, target date, work experience, industry, like and required skills. Additionally you can add your address or just set it to remote. And for hierarchy you can add questions like some questions that you want to add \r\nfor the interview and you can write the job description. And when you save this job, it directly, all the data directly goes to hierarchy in the hierarchy database and similar job is created in hierarchy. Like when I refresh the dashboard of hierarchy, I got one job which is created in Zohor route with the same posting title, name, location and all the other details like redefined questions, what we have defined in Zohor route when we created a job there.",
      "method": "text_vader"
    },
    "combined_sentiment": {
      "sentiment_label": "positive",
      "sentiment_score": 0.87396,
      "audio_contribution": 0.3,
      "text_contribution": 0.7,
      "method": "combined"
    }
  },
  "speaking_style": {
    "primary_style": "conversational",
    "characteristics": [
      "loud/assertive",
      "normal_paced"
    ],
    "style_scores": {
      "expressiveness": 0.5,
      "energy_level": 1,
      "rate_energy": 0.6,
      "articulation": 0.6
    },
    "engagement_score": 0.69,
    "engagement_level": "medium",
    "speaking_rate": 2.8255588921421304,
    "features": {
      "F0semitoneFrom27.5Hz_sma3nz_amean": 25.398834228515625,
      "F0semitoneFrom27.5Hz_sma3nz_stddevNorm": 0.163776695728302,
      "F0semitoneFrom27.5Hz_sma3nz_percentile20.0": 24.38681983947754,
      "F0semitoneFrom27.5Hz_sma3nz_percentile50.0": 26.216537475585938,
      "F0semitoneFrom27.5Hz_sma3nz_percentile80.0": 27.540863037109375,
      "F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2": 3.154043197631836,
      "F0semitoneFrom27.5Hz_sma3nz_meanRisingSlope": 321.321533203125,
      "F0semitoneFrom27.5Hz_sma3nz_stddevRisingSlope": 429.9610595703125,
      "F0semitoneFrom27.5Hz_sma3nz_meanFallingSlope": 175.2729949951172,
      "F0semitoneFrom27.5Hz_sma3nz_stddevFallingSlope": 424.4355773925781,
      "loudness_sma3_amean": 0.5367891788482666,
      "loudness_sma3_stddevNorm": 0.7765412926673889,
      "loudness_sma3_percentile20.0": 0.21141958236694336,
      "loudness_sma3_percentile50.0": 0.2869245707988739,
      "loudness_sma3_percentile80.0": 0.9220898747444153,
      "loudness_sma3_pctlrange0-2": 0.7106702923774719,
      "loudness_sma3_meanRisingSlope": 9.934245109558105,
      "loudness_sma3_stddevRisingSlope": 5.842768669128418,
      "loudness_sma3_meanFallingSlope": 6.683823585510254,
      "loudness_sma3_stddevFallingSlope": 3.805147886276245,
      "spectralFlux_sma3_amean": 0.38484567403793335,
      "spectralFlux_sma3_stddevNorm": 1.0411208868026733,
      "mfcc1_sma3_amean": 28.481657028198242,
      "mfcc1_sma3_stddevNorm": 0.4586266875267029,
      "mfcc2_sma3_amean": 12.125167846679688,
      "mfcc2_sma3_stddevNorm": 0.947922945022583,
      "mfcc3_sma3_amean": 14.49470329284668,
      "mfcc3_sma3_stddevNorm": 0.9539199471473694,
      "mfcc4_sma3_amean": -1.223023533821106,
      "mfcc4_sma3_stddevNorm": -9.290997505187988,
      "jitterLocal_sma3nz_amean": 0.03674738481640816,
      "jitterLocal_sma3nz_stddevNorm": 2.0820765495300293,
      "shimmerLocaldB_sma3nz_amean": 1.3986800909042358,
      "shimmerLocaldB_sma3nz_stddevNorm": 0.6975535750389099,
      "HNRdBACF_sma3nz_amean": 3.854627847671509,
      "HNRdBACF_sma3nz_stddevNorm": 1.0428752899169922,
      "logRelF0-H1-H2_sma3nz_amean": 4.729794025421143,
      "logRelF0-H1-H2_sma3nz_stddevNorm": 2.6739046573638916,
      "logRelF0-H1-A3_sma3nz_amean": 26.64825439453125,
      "logRelF0-H1-A3_sma3nz_stddevNorm": 0.4686312973499298,
      "F1frequency_sma3nz_amean": 547.750244140625,
      "F1frequency_sma3nz_stddevNorm": 0.3156437575817108,
      "F1bandwidth_sma3nz_amean": 1237.524169921875,
      "F1bandwidth_sma3nz_stddevNorm": 0.1861531287431717,
      "F1amplitudeLogRelF0_sma3nz_amean": -108.35324096679688,
      "F1amplitudeLogRelF0_sma3nz_stddevNorm": -0.8441333174705505,
      "F2frequency_sma3nz_amean": 1614.9537353515625,
      "F2frequency_sma3nz_stddevNorm": 0.17385117709636688,
      "F2bandwidth_sma3nz_amean": 983.458984375,
      "F2bandwidth_sma3nz_stddevNorm": 0.41720184683799744,
      "F2amplitudeLogRelF0_sma3nz_amean": -116.37622833251953,
      "F2amplitudeLogRelF0_sma3nz_stddevNorm": -0.709421694278717,
      "F3frequency_sma3nz_amean": 2630.452392578125,
      "F3frequency_sma3nz_stddevNorm": 0.11881374567747116,
      "F3bandwidth_sma3nz_amean": 847.8409423828125,
      "F3bandwidth_sma3nz_stddevNorm": 0.40621843934059143,
      "F3amplitudeLogRelF0_sma3nz_amean": -117.3922348022461,
      "F3amplitudeLogRelF0_sma3nz_stddevNorm": -0.6942353248596191,
      "alphaRatioV_sma3nz_amean": -21.392736434936523,
      "alphaRatioV_sma3nz_stddevNorm": -0.39357879757881165,
      "hammarbergIndexV_sma3nz_amean": 27.78486442565918,
      "hammarbergIndexV_sma3nz_stddevNorm": 0.3582386076450348,
      "slopeV0-500_sma3nz_amean": 0.03411111235618591,
      "slopeV0-500_sma3nz_stddevNorm": 1.1248749494552612,
      "slopeV500-1500_sma3nz_amean": -0.037521105259656906,
      "slopeV500-1500_sma3nz_stddevNorm": -0.42334139347076416,
      "spectralFluxV_sma3nz_amean": 0.6357573866844177,
      "spectralFluxV_sma3nz_stddevNorm": 0.6553272008895874,
      "mfcc1V_sma3nz_amean": 33.98802947998047,
      "mfcc1V_sma3nz_stddevNorm": 0.3325888216495514,
      "mfcc2V_sma3nz_amean": 16.367998123168945,
      "mfcc2V_sma3nz_stddevNorm": 0.7203280925750732,
      "mfcc3V_sma3nz_amean": 19.063474655151367,
      "mfcc3V_sma3nz_stddevNorm": 0.8827200531959534,
      "mfcc4V_sma3nz_amean": -0.5461152791976929,
      "mfcc4V_sma3nz_stddevNorm": -25.980070114135742,
      "alphaRatioUV_sma3nz_amean": -12.362948417663574,
      "hammarbergIndexUV_sma3nz_amean": 17.639482498168945,
      "slopeUV0-500_sma3nz_amean": 0.006461610551923513,
      "slopeUV500-1500_sma3nz_amean": -0.02062627114355564,
      "spectralFluxUV_sma3nz_amean": 0.14661036431789398,
      "loudnessPeaksPerSec": 2.106935739517212,
      "VoicedSegmentsPerSec": 2.7572388648986816,
      "MeanVoicedSegmentLengthSec": 0.167243093252182,
      "StddevVoicedSegmentLengthSec": 0.2018136978149414,
      "MeanUnvoicedSegmentLength": 0.187392458319664,
      "StddevUnvoicedSegmentLength": 0.19049286842346191,
      "equivalentSoundLevel_dBp": -21.295154571533203
    }
  },
  "fillers": {
    "audio_fillers": {
      "filler_count": 38,
      "fillers": [
        {
          "start": 0.16253968253968254,
          "end": 1.1261678004535147,
          "duration": 0.9636281179138322,
          "confidence": 0.6
        },
        {
          "start": 5.874648526077098,
          "end": 6.745396825396826,
          "duration": 0.870748299319728,
          "confidence": 0.6
        },
        {
          "start": 8.370793650793651,
          "end": 8.823582766439909,
          "duration": 0.452789115646258,
          "confidence": 0.6
        },
        {
          "start": 9.392471655328798,
          "end": 10.437369614512471,
          "duration": 1.0448979591836736,
          "confidence": 0.6
        },
        {
          "start": 15.905668934240364,
          "end": 16.81124716553288,
          "duration": 0.905578231292516,
          "confidence": 0.6
        },
        {
          "start": 20.29424036281179,
          "end": 21.257868480725623,
          "duration": 0.9636281179138315,
          "confidence": 0.6
        },
        {
          "start": 24.322902494331068,
          "end": 24.647981859410432,
          "duration": 0.32507936507936463,
          "confidence": 0.6
        },
        {
          "start": 26.760997732426304,
          "end": 31.37015873015873,
          "duration": 4.6091609977324275,
          "confidence": 0.6
        },
        {
          "start": 34.17977324263039,
          "end": 38.22004535147392,
          "duration": 4.040272108843531,
          "confidence": 0.6
        },
        {
          "start": 40.29823129251701,
          "end": 40.774240362811796,
          "duration": 0.47600907029478634,
          "confidence": 0.6
        },
        {
          "start": 43.8508843537415,
          "end": 44.651972789115646,
          "duration": 0.8010884353741474,
          "confidence": 0.6
        },
        {
          "start": 45.59238095238096,
          "end": 50.53823129251701,
          "duration": 4.9458503401360545,
          "confidence": 0.6
        },
        {
          "start": 51.98947845804989,
          "end": 55.43764172335601,
          "duration": 3.448163265306121,
          "confidence": 0.6
        },
        {
          "start": 56.32,
          "end": 56.842448979591836,
          "duration": 0.5224489795918359,
          "confidence": 0.6
        },
        {
          "start": 57.46938775510204,
          "end": 60.80145124716553,
          "duration": 3.33206349206349,
          "confidence": 0.6
        },
        {
          "start": 61.881179138322,
          "end": 68.24344671201814,
          "duration": 6.362267573696144,
          "confidence": 0.6
        },
        {
          "start": 71.8077097505669,
          "end": 72.57396825396826,
          "duration": 0.7662585034013603,
          "confidence": 0.6
        },
        {
          "start": 74.43156462585034,
          "end": 74.91918367346939,
          "duration": 0.48761904761904873,
          "confidence": 0.6
        },
        {
          "start": 77.29922902494332,
          "end": 78.123537414966,
          "duration": 0.8243083900226793,
          "confidence": 0.6
        },
        {
          "start": 79.98113378684808,
          "end": 80.4107029478458,
          "duration": 0.4295691609977297,
          "confidence": 0.6
        },
        {
          "start": 81.25823129251701,
          "end": 81.85034013605443,
          "duration": 0.5921088435374173,
          "confidence": 0.6
        },
        {
          "start": 83.03455782312925,
          "end": 83.34802721088435,
          "duration": 0.3134693877551058,
          "confidence": 0.6
        },
        {
          "start": 83.54539682539682,
          "end": 98.85895691609977,
          "duration": 15.31356009070295,
          "confidence": 0.6
        },
        {
          "start": 101.26222222222222,
          "end": 102.78312925170069,
          "duration": 1.5209070294784652,
          "confidence": 0.6
        },
        {
          "start": 106.30095238095238,
          "end": 107.00916099773242,
          "duration": 0.7082086167800412,
          "confidence": 0.6
        },
        {
          "start": 107.68253968253968,
          "end": 108.01922902494331,
          "duration": 0.3366893424036306,
          "confidence": 0.6
        },
        {
          "start": 109.86521541950114,
          "end": 110.27156462585035,
          "duration": 0.4063492063492049,
          "confidence": 0.6
        },
        {
          "start": 112.64,
          "end": 113.55718820861678,
          "duration": 0.9171882086167784,
          "confidence": 0.6
        },
        {
          "start": 117.64390022675737,
          "end": 118.43337868480725,
          "duration": 0.789478458049885,
          "confidence": 0.6
        },
        {
          "start": 119.06031746031746,
          "end": 120.2445351473923,
          "duration": 1.1842176870748347,
          "confidence": 0.6
        },
        {
          "start": 122.42721088435374,
          "end": 123.08897959183673,
          "duration": 0.6617687074829917,
          "confidence": 0.6
        },
        {
          "start": 123.86684807256236,
          "end": 124.24997732426304,
          "duration": 0.38312925170068013,
          "confidence": 0.6
        },
        {
          "start": 126.47909297052155,
          "end": 127.34984126984128,
          "duration": 0.8707482993197289,
          "confidence": 0.6
        },
        {
          "start": 129.30031746031747,
          "end": 129.62539682539682,
          "duration": 0.32507936507934687,
          "confidence": 0.6
        },
        {
          "start": 130.8328344671202,
          "end": 131.1114739229025,
          "duration": 0.2786394557822973,
          "confidence": 0.6
        },
        {
          "start": 133.93269841269841,
          "end": 135.05886621315193,
          "duration": 1.1261678004535156,
          "confidence": 0.6
        },
        {
          "start": 135.92961451247166,
          "end": 136.51011337868482,
          "duration": 0.580498866213162,
          "confidence": 0.6
        },
        {
          "start": 138.25160997732428,
          "end": 145.10149659863947,
          "duration": 6.849886621315193,
          "confidence": 0.6
        }
      ],
      "method": "audio_based"
    },
    "text_fillers": {
      "filler_count": 9,
      "fillers": [
        {
          "word": "like",
          "start_char": 190,
          "end_char": 194
        },
        {
          "word": "like",
          "start_char": 385,
          "end_char": 389
        },
        {
          "word": "like",
          "start_char": 461,
          "end_char": 465
        },
        {
          "word": "like",
          "start_char": 591,
          "end_char": 595
        },
        {
          "word": "like",
          "start_char": 837,
          "end_char": 841
        },
        {
          "word": "like",
          "start_char": 1001,
          "end_char": 1005
        },
        {
          "word": "so",
          "start_char": 0,
          "end_char": 2
        },
        {
          "word": "so",
          "start_char": 105,
          "end_char": 107
        },
        {
          "word": "so",
          "start_char": 351,
          "end_char": 353
        }
      ],
      "text": "So in this video I will show you how you can create and candidate in hierarchy directly via Zohor route. So I am logging in and showing you that there was no job initially in the hierarchy. Like it is a testing seems you haven't posted any job. And then when I go to Zohor route and go in the section of job openings and click on create job openings. So there are \r\nsome required fields like job posting title, blind name, target date, work experience, industry, like and required skills. Additionally you can add your address or just set it to remote. And for hierarchy you can add questions like some questions that you want to add for the interview and you can write the job description. And when you save this job, it directly, all the data directly goes to hierarchy in the hierarchy database \r\nand similar job is created in hierarchy. Like when I refresh the dashboard of hierarchy, I got one job which is created in Zohor route with the same posting title, name, location and all the other details like redefined questions, what we have defined in Zohor route when we created a job there.",
      "method": "text_based"
    },
    "combined_count": 38,
    "filler_rate_per_minute": 15.712864083131848
  }
}
    
    print("\n🎨 Enhanced Audio Psychology Visualization System Ready!")
    print("Usage: visualize_audio_analysis_detailed(your_analysis_results)")
    
    # Demonstrate with sample data
    print("\n📊 Creating sample visualizations...")
    visualize_audio_analysis_detailed(sample_results)
