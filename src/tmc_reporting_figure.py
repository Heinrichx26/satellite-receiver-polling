from tmc_chart_style import BLUE, COPPER, GRID, INK, OUT, SLATE, np, output, pd, plt


def reporting():
    figure, axes = plt.subplots(1, 3, figsize=(7.16, 2.04), sharey=True)
    figure.subplots_adjust(left=.083, right=.986, bottom=.225, top=.736, wspace=.135)
    series = [('predicted', BLUE, '-', 'o', 'Groups in advance'),
              ('assigned', SLATE, (0, (2, 1.8)), 's', 'Separate assignment'),
              ('adaptive', COPPER, (0, (5, 1.6)), '^', 'Selective reassignment')]
    panels = [('curve', '(a)  United States'), ('levels', '(b)  Europe: Mozi'),
              ('flying_levels', '(c)  Europe: Flying Laptop')]
    for index, (suffix, title) in enumerate(panels):
        values = pd.read_csv(OUT/('reporting_'+suffix+'.csv'))
        axis = axes[index]
        if index == 0:
            values = values[values.slot <= 150]
            values = pd.concat([values.iloc[[0]].assign(slot=0.), values], ignore_index=True)
            axis.set_xticks([0,30,60,90,120,150])
            axis.set_xlim(-2,152)
            axis.set_xlabel('Stage duration (s)')
            axis.set_ylabel('Messages saved (%)')
        else:
            values = values[values.subset == 'all']
            axis.set_xlim(-1,101)
            axis.set_xticks([0,20,40,60,80,99])
            axis.set_xlabel('Cloud cover cutoff (%)')
        axis.set_title(title, loc='left', fontsize=8.7, pad=3.8)
        axis.set_ylim(-9,76)
        axis.set_yticks([0,20,40,60])
        axis.grid(axis='y', color=GRID)
        axis.axhline(0, color=INK, lw=.55)
        for field, color, style, marker, label in series:
            if index == 0 and field == 'assigned':
                continue
            horizontal = values.slot if index == 0 else values.level
            percent = 100*(1-values[field]/values.one)
            axis.plot(horizontal, percent, color=color, ls=style, lw=1.12,
                      drawstyle='steps-pre' if index == 0 else 'default',
                      marker=marker, markevery=((9 if field == 'assigned' else 5), 13) if index else (4, 11), ms=3.15, mew=.75,
                      mfc='white' if field != 'predicted' else color, label=label)
    figure.legend(*axes[1].get_legend_handles_labels(), loc='upper center', ncol=3,
                  columnspacing=2.35, handlelength=2.45, bbox_to_anchor=(.528,.957))
    output(figure, 'reporting')


def sensitivity():
    cases = pd.read_csv(OUT/'reporting_switching.csv')
    fixed = pd.read_csv(OUT/'reporting_deadline.csv')
    figure, axes = plt.subplots(1, 3, figsize=(7.16, 2.08))
    figure.subplots_adjust(left=.082, right=.981, bottom=.236, top=.77, wspace=.32)
    for index, (period, name) in enumerate([('mozi','(a)  Mozi'),('transfer','(b)  Flying Laptop')]):
        axis = axes[index]
        data = cases[cases.period == period]
        endpoint = data.upper.iloc[-1]
        horizontal = np.r_[data[['lower','upper']].to_numpy().ravel(),endpoint]
        snapshot = np.r_[data.snapshot,0]
        service = np.r_[data[['service','left_limit']].to_numpy().ravel(),0]
        axis.plot(np.r_[data.lower,endpoint],snapshot,color=BLUE,ls='--',lw=1.1,label='At observation')
        axis.plot(horizontal,service,color=COPPER,lw=1.1,label='During service')
        axis.set_xlim(-6,500)
        axis.set_ylim(-1200,4750)
        axis.set_yticks([-1000,0,2000,4000])
        axis.set_xticks([0,150,300,450])
        axis.set_xlabel('Cost per switch (s)')
        axis.set_title(name, loc='left',fontsize=8.7,pad=4)
        axis.grid(axis='y')
        axis.axhline(0,lw=.55,color=INK)
        root = data.zero.dropna().iat[0]
        axis.plot([root],[0],marker='o',ms=4,mfc='white',mew=1,mec=COPPER)
    axes[0].set_ylabel('Total net gain (s)')
    axes[0].legend(ncol=2,loc='lower center',bbox_to_anchor=(1.19,1.26),columnspacing=1.6)
    axis = axes[2]
    overhead = np.sort(fixed.worst-fixed.protected)[::-1]
    costs = fixed.protected.sum() + np.r_[0,np.cumsum(overhead)]
    axis.grid(axis='y')
    axis.plot(costs, color=BLUE,lw=1.25)
    axis.axhline(fixed.repeat.sum(),color=SLATE,ls='--',lw=1.1)
    axis.plot([57],[costs[57]],marker='o',mfc='white',ms=4,mew=1,mec=BLUE)
    axis.text(610,4230,'Selective',ha='right',fontsize=8.2,color=BLUE)
    axis.text(610,3650,'Duplicate all',ha='right',fontsize=8.2,color=SLATE)
    axis.set_xlim(-5,635)
    axis.set_xticks([0,200,400,600])
    axis.set_ylim(2140,5280)
    axis.set_yticks([2500,3500,4500])
    axis.set_title('(c)  Maximum messages',loc='left',fontsize=8.7,pad=4)
    axis.set_xlabel('Windows with an erasure')
    output(figure,'sensitivity')


if __name__ == '__main__':
    reporting()
    sensitivity()
