class FramerAnimations {
    static easings = {
        spring: 'cubic-bezier(0.34, 1.56, 0.64, 1)',
        smooth: 'cubic-bezier(0.4, 0, 0.2, 1)',
        bounce: 'cubic-bezier(0.68, -0.55, 0.265, 1.55)',
        easeOut: 'cubic-bezier(0.16, 1, 0.3, 1)',
        easeInOut: 'cubic-bezier(0.4, 0, 0.2, 1)'
    };

    static animate(element, properties, options = {}) {
        const {
            duration = 0.6,
            easing = this.easings.spring,
            delay = 0,
            onComplete = null
        } = options;

        element.style.transition = `all ${duration}s ${easing} ${delay}s`;
        Object.keys(properties).forEach(key => {
            element.style[key] = properties[key];
        });

        if (onComplete) {
            setTimeout(onComplete, (duration + delay) * 1000);
        }
    }

    static stagger(elements, properties, options = {}) {
        const {
            staggerDelay = 0.05,
            duration = 0.5,
            easing = this.easings.smooth,
            startDelay = 0
        } = options;

        elements.forEach((element, index) => {
            if (element) {
                const delay = startDelay + (index * staggerDelay);
                this.animate(element, properties, { duration, easing, delay });
            }
        });
    }

    static pulse(element, options = {}) {
        const { scale = 1.05, duration = 0.25 } = options;
        const originalTransform = element.style.transform || 'scale(1)';
        element.style.transition = `transform ${duration}s ${this.easings.spring}`;
        element.style.transform = `scale(${scale})`;
        setTimeout(() => {
            element.style.transform = originalTransform;
        }, duration * 1000);
    }

    static initPageAnimations() {
        this.stagger(document.querySelectorAll('.card'), {
            opacity: '1',
            transform: 'translateY(0)'
        }, { staggerDelay: 0.08, duration: 0.6, startDelay: 0.15 });

        this.stagger(document.querySelectorAll('.stat-item'), {
            opacity: '1',
            transform: 'translateX(0)'
        }, { staggerDelay: 0.05, duration: 0.5, startDelay: 0.35 });

        this.stagger(document.querySelectorAll('.btn'), {
            opacity: '1',
            transform: 'scale(1)'
        }, { staggerDelay: 0.06, duration: 0.5, startDelay: 0.5 });

        this.stagger(document.querySelectorAll('.steps-list li'), {
            opacity: '1',
            transform: 'translateX(0)'
        }, { staggerDelay: 0.08, duration: 0.5, startDelay: 0.65 });
    }
}